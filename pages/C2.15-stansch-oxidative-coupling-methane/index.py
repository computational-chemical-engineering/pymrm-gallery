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
# title: "Stansch, Mleczko and Baerns (1997): what limits the C2 yield in oxidative coupling of methane, and which printed rates to use"
# description: "A ten-step rate set for oxidative coupling of methane in a nine-species plug flow where oxygen runs out at a finite contact time: which loss caps the C2 yield at which temperature, and why to use the paper's Table 3 and not three of its quoted rate ratios."
# categories: [sec:C, struct:S2, tier:T2, data:tier4]
# date: 2026-12-22
# ---
#
# # Stansch, Mleczko and Baerns (1997): what limits the C2 yield in oxidative coupling of methane, and which printed rates to use
#
# **Catalog ID:** `C2.15` · **Structures:** `S2` · **Tier:** T2
#
# Oxidative coupling turns methane into ethane, and ethane into ethylene, over a solid catalyst with a little
# oxygen. The same oxygen also burns methane, ethane and ethylene. Stansch, Mleczko and Baerns measured this
# over La2O3/CaO and fitted a rate for each of ten reactions.
#
# **In the rate equations of Stansch, Mleczko and Baerns (1997), the main loss of C2 yield (methane fed that ends as
# ethane or ethylene) changes near 814 °C: direct oxidation of methane below it, oxidation of ethane (to ethylene) and
# of ethylene (to CO) above it.** Halving the first adds 4.3 points at 750 °C and 0.5 at 900 °C; halving the second
# adds 0.3 and 3.9. The six runs at 830 °C do not fix that temperature: three refits of similar error give 767 °C,
# 840 °C, or no change up to 955 °C. Calculated for 70 % CH4, 10 % O2, isothermal, 1 atm, to oxygen exhaustion.
#
# Take the constants from Table 3 and not from the rate ratios on p. 2576: three of the five do not follow from
# the table (0.49, 0.16 and 2616 against 5, 42 and 230), and for the first two the measured runs side with the
# table.
#
# The paper says in words that the higher reactivity of the C2+ products limits the yield in fixed beds (p. 2568,
# from the literature) and that the ethane yield "is strongly influenced by consecutive reactions, especially at
# high temperatures" (p. 2570). It explains the better selectivity at high temperature by the activation energies
# (p. 2577). The numbers above are this page's.
# A halved rate is a sensitivity of the rate set, not a catalyst that exists.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.15-stansch-oxidative-coupling-methane"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div, NumJac, newton,
# checks.observed_orders and checks.find_roots. scipy: the second route and the bounded searches.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers (``<<name:fmt>>``) are written by code, so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Methane is hard to activate; its coupling products are not. That is the problem of oxidative coupling: the
# wanted products, ethane and ethylene, are intermediates between methane and carbon oxides, and all steps draw on one
# limited reactant, oxygen. When the oxygen is gone the C2 yield is fixed, apart from slow
# steam reforming of ethylene. An engineer who wants a higher yield has to know which loss to attack: the
# methane that burns directly, or the C2 that burns after it was made.
#
# The paper offers "comprehensive kinetics" to answer such questions, from 135 experiments in a small fixed bed.
# To use it, one has to know which of its printed numbers to trust. This page therefore asks two questions: what
# limits the C2 yield in this rate set, and do the paper's table, its quoted rate ratios and its measured runs agree
# with each other?

# %% [markdown]
# ## The published model
#
# **Reactions (Eqs. 2 to 11, p. 2573).**
#
# | step | reaction | role |
# |---|---|---|
# | 1 | CH4 + 2 O2 → CO2 + 2 H2O | direct oxidation of methane |
# | 2 | 2 CH4 + ½ O2 → C2H6 + H2O | coupling, the wanted step |
# | 3 | CH4 + O2 → CO + H2O + H2 | direct oxidation of methane |
# | 4 | CO + ½ O2 → CO2 | |
# | 5 | C2H6 + ½ O2 → C2H4 + H2O | oxidation of ethane to ethylene |
# | 6 | C2H4 + 2 O2 → 2 CO + 2 H2O | oxidation of ethylene |
# | 7 | C2H6 → C2H4 + H2 | gas phase, no catalyst |
# | 8 | C2H4 + 2 H2O → 2 CO + 4 H2 | steam reforming of ethylene |
# | 9, 10 | CO + H2O → CO2 + H2, and back | water-gas shift |
#
# **Rates (Eqs. 12 to 17, p. 2573).** With $k_j = k_{0,j}e^{-E_{a,j}/RT}$, $K_j = K_{0,j}e^{-\Delta H_j/RT}$ and $p$ in Pa,
#
# $$r_2 = \frac{k_2\,(K_{O_2}p_{O_2})^{0.40}\,p_{CH_4}}{[1 + (K_{O_2}p_{O_2})^{0.40} + K_{2,CO_2}\,p_{CO_2}]^2}, \qquad
#   r_j = \frac{k_j\,p_C^{m_j}\,p_{O_2}^{n_j}}{(1 + K_{j,CO_2}\,p_{CO_2})^{n}},\quad j = 1, 3, 4, 5, 6,$$
#
# where C is the carbon species of the step, and $r_7 = k_7 p_{C_2H_6}$, $r_8 = k_8 p_{C_2H_4}^{0.97}p_{H_2O}^{0}$,
# $r_9 = k_9 p_{CO}p_{H_2O}$, $r_{10} = k_{10}p_{CO_2}p_{H_2}$. Three places need a decision:
#
# - **Eq. 12 prints the enthalpy and the pressure of O2 in the CO2 term.** The text says that oxygen and carbon
#   dioxide compete for the same site (p. 2573), so the page uses those of CO2 and scores both forms.
# - **Eq. 12 prints the order of oxygen as $n_2$ above the line and as $n$ below it.** The page uses $n_2$ = 0.40 in both; the
#   text speaks of one exponent, 0.4, "in eq 12 for the adsorption term" (p. 2576).
# - **Eq. 13 prints an exponent $n$ without a value.** The page uses 2 (CHOSEN) and scores 1 and $n_j$ too.
#
# **Reactor.** The paper uses a one-dimensional plug flow with the change of gas volume included (p. 2569). With
# $F_i$ in mol of $i$ per mol fed and $x = m_{cat}/\dot V_{STP}$ in kg s/m³,
#
# $$\frac{dF_i}{dx} = \frac{1000}{c_{STP}}\Big[\sum_{j\ne 7}\nu_{ij}r_j + \nu_{i7}\,r_7\,v_g\Big], \qquad p_i = P\,\frac{F_i}{\sum_k F_k},
#   \qquad F_i(0) = F_{i,0},$$
#
# with $v_g$ the gas volume per gram of catalyst, needed because step 7 is a rate per gas volume.
#
# | symbol | code | | symbol | code |
# |---|---|---|---|---|
# | $k_{0,j}, E_{a,j}, K_{0,j}, \Delta H_j, m_j, n_j$ | `TABLE3`, `table_constants` | | $r_j$ | `Kinetics.at(T)`, `step_rates` |
# | $x$ | `x_f`, `x_ex` | | $\nu_{ij}$ | `NU` |
# | $F_i$ | `StanschPlugFlow.y` (per 100 mol fed) | | $v_g$ | `vg` |

# %% [markdown]
# ## Parameters and assumptions

# %%
print("Table 3 (p. 2574), typed from the page image; energies in kJ/mol, K in 1/Pa")
print("step         k0    Ea      K_CO2   dH_CO2     m     n")
for j, (k0, e, kc, h, m_, n_) in M.TABLE3.items():
    print(f"{j:4d} {k0:10.3g} {e:5d} " + (f"{kc:10.3g} {h:8d}" if kc else " " * 19) + f" {m_:5.2f} {n_:5.2f}")
print(f"step 2, oxygen adsorption: K_O2 = {M.K_O2:.3g} 1/Pa, dH = {M.DH_O2} kJ/mol")
print("state of p. 2576: 800 C;", ", ".join(f"{s} {v / 1e3:g} kPa" for s, v in M.STATE.items()))

# %% [markdown]
# The unit of $k_{0,j}$ is mol/(g s Pa$^{m+n}$) in the head of Table 3, and mol/(m³ s Pa) for step 7 (footnote a). For step 2 the page reads
# it as mol/(g s Pa), because the oxygen factor of Eq. 12 is dimensionless; the table does not say so. There is no reference temperature.
#
# **CHOSEN by the page, because the paper does not print them for a run:**
#
# - Total pressure 101.325 kPa (printed range 100 to 130 kPa, Table 2), and STP as 0 °C and 1 atm.
# - Isothermal at the printed temperature, which is that of the hot spot (p. 2570). The authors used measured temperature profiles
#   (p. 2569), with gradients up to 150 °C (p. 2570), so the page does not reproduce their simulations.
# - Gas volume 0.37 cm³ per gram of catalyst. The printed ratio of ethane oxidation to gas-phase dehydrogenation,
#   1121, asks for 0.371 (R3). A bed with voidage 0.40 and equal volumes of quartz and catalyst (3600 kg/m³, p. 2568) has 0.370; that is
#   consistent, not a test.
# - "Ethylene+" of the figures contains propane and propene (p. 2569), with a C3+ selectivity below 3 % (p. 2570); it is
#   compared with C2H4.
# - The measure of a loss: its rate is halved and the C2 yield at oxygen exhaustion is computed again.
# - Exponent 2 in Eq. 13, total carbon as basis in Fig. 4, the smoothing pressure, the grids and every threshold.

# %% [markdown]
# ## The data
#
# All runs are in figures. The points below were DIGITISED from the native bitmaps; each file has a sidecar with
# its reading error. The authors fitted Table 3 to these runs, so agreement with them is no independent test of the
# rate set.
#
# | figure | content | use here |
# |---|---|---|
# | 2 | conversions and yields against contact time, 700 and 830 °C | R2, R3 |
# | 3 | ethane without oxygen | shown in R5, not scored: it depends on the gas volume, not printed |
# | 4 | ethylene and steam without oxygen | R5 |
# | 5 | rates against CH4 pressure | 700 °C in R4; the 750 °C axis has no printed scale factor |
# | 6, 7 | rates against O2 and CO2 pressure | R4 |
# | 9 | calculated against measured | only the upper ethane points (9c), for the size of the calculated yields (R3) |

# %%
FILES = {"fig2": "fig2", "fig3": "fig3", "fig4": "fig4", "fig5": "fig5-700C", "fig6": "fig6", "fig7": "fig7", "fig9": "fig9c-top"}
DATA = {k: load_data(f"stansch-1997-{f}.csv", page=PAGE) for k, f in FILES.items()}
for k, f in FILES.items():
    print(f"{k}: {len(DATA[k]):3d} rows  {load_meta(f'stansch-1997-{f}.csv', page=PAGE)['acquisition']['figure']}")
print(cite_data(load_meta("stansch-1997-fig2.csv", page=PAGE)))
_tab = load_data("check_values.csv", page=PAGE)
DATA["check"] = dict(zip(_tab.name, _tab.value))
_f = DATA["fig2"][DATA["fig2"].T_C == 830].groupby("quantity").value_pct.apply(lambda s: s.to_numpy())
_bal = np.abs(_f["Y_C2H6"] + _f["Y_C2H4+"] + _f["Y_CO"] + _f["Y_CO2"] - _f["X_CH4"])
say("Check of the digitisation: in the six 830 °C runs the four carbon yields add up to the methane conversion within <<b:.2f>> % (absolute).",
    b=np.ceil(100 * _bal.max()) / 100)

# %% [markdown]
# ## PyMRM implementation
#
# `StanschPlugFlow` solves all cells and all nine species as one Newton system; nothing is marched.
#
# - **Unknown:** mol of each species per 100 mol fed, shape `(n, 9)`, space first and species last.
# - **Operators, assembled once:** `construct_convflux_upwind` with unit velocity and `construct_div`; the inlet flow is given
#   (`a = 0, b = 1, d = feed`), the outlet is convection only (`outflow`).
# - **Source:** `NumJac((n, 9))` couples the nine species within a cell.
# - **Oxygen vanishes at a finite contact time,** because its orders at low pressure (0.37, 0.40, 0.55) are below 1. The slope of
#   $p^{n}$ is infinite at zero, so $p^n$ is replaced by $p\,(p^2+\delta^2)^{(n-1)/2}$ with $\delta$ = 0.01 Pa. With `bounds=(0, inf)` and
#   `damping="monotone"` the solve starts from the feed composition in every cell.
# - **Grid:** the contact times of Fig. 2 lie on faces, with equal numbers of cells between them, uniform in $\ln(1+x)$. With upwind convection the
#   cell value is the value at the cell's right face.
#
# `OxygenMarch` is the second route: the same balances with the oxygen flow as independent variable (SciPy). Exhaustion is then
# an end point and not a kink, so yields at exhaustion and roots come from this route. The two routes share the rate function and
# nothing of the discretisation. The rates are written twice, in `Kinetics.at` and in `step_rates`.

# %%
CHECK = assert_check_values(M.check_quantities(), page=PAGE)
C0 = M.Config()
K0 = C0.kin
_p = np.array([(M.STATE | M.UNPRINTED | {"N2": 0.0})[s] for s in M.SPECIES])
_a, _b = K0.at(M.STATE_T)(_p), M.step_rates(M.table_constants(), M.STATE_T, M.STATE | M.UNPRINTED)
assert max(abs(_a[j - 1] / v - 1) for j, v in _b.items()) < 1e-12
_m = M.StanschPlugFlow(K0, 830, n=48)
_y = np.tile(_m.y0, (48, 1)) * 0.9 + np.array([0, 0, 1, 0.5, 1, 1, 3, 1, 0])
_cj = check_jacobian(_m.residual, _y, rtol=1e-4)
assert _cj["ok"]
print(f"check_jacobian: relative mismatch below 1e-4 (here {_cj['max_rel_error']:.1e})")
B = M.run(C0, tuple(M.STUDIES), DATA, TIMES)
assert all(np.isfinite(r[2]) for r in B["crossings"])      # every alternative of the page has a crossing
print(f"newton iterations on 384, 768 and 1536 cells: {B['nfev']}, no restart")

# %% [markdown]
# ## Results
#
# ### R1. What caps the C2 yield (page's own calculation)
#
# At oxygen exhaustion the C2 yield is at its largest. The figure shows what halving each group of steps adds to it.

# %%
_s = time.time()
TT = np.linspace(700, 955, 18)
G = {k: np.array([M.c2_exhaustion(K0.scaled({j: 0.5 for j in js}), T) for T in TT])
     for k, js in (("base", ()), ("a", (1, 3)), ("b", (5, 6)), ("5", (5,)), ("6", (6,)))}
O2 = np.array([100 * M.OxygenMarch(K0, T).exhaust().extents * -M.NU[:, 1] / 0.1 for T in TT])
TIMES["figure 1"] = time.time() - _s
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(TT, G["a"] - G["base"], "C0", lw=2, label="direct oxidation of CH4 (steps 1 and 3)")
ax[0].plot(TT, G["b"] - G["base"], "C3", lw=2, label="oxidation of C2H6 and C2H4 (steps 5 and 6)")
ax[0].plot(TT, G["5"] - G["base"], "C3--", lw=1, label="only C2H6 to C2H4 (step 5)")
ax[0].plot(TT, G["6"] - G["base"], "C3:", lw=1.4, label="only C2H4 to CO (step 6)")
ax[0].axvline(B["T_cross"], color="0.4", lw=0.8)
ax[0].set(xlabel="temperature, °C", ylabel="gain in C2 yield, points", title="Gain when the rate is halved", ylim=(-0.2, 6.3))
ax[0].legend(fontsize=8, loc="upper left")
ax[1].stackplot(TT, O2[:, 0] + O2[:, 2], O2[:, 1], O2[:, 3], O2[:, 4], O2[:, 5],
                labels=["CH4 to CO, CO2 (1, 3)", "coupling (2)", "CO to CO2 (4)", "C2H6 to C2H4 (5)", "C2H4 to CO (6)"],
                colors=["C0", "C2", "0.75", "salmon", "C3"], alpha=0.85)
ax[1].set(xlabel="temperature, °C", ylabel="share of the oxygen fed, %", title="Where the oxygen goes", ylim=(0, 100), xlim=(700, 955))
ax[1].legend(fontsize=8, loc="lower left")
fig.suptitle("Isothermal plug flow, 70 % CH4, 10 % O2, 101.325 kPa, at oxygen exhaustion")
fig.tight_layout()
plt.show()

# %%
print("T, C   x at exhaustion   C2 yield   gain (1, 3)   gain (5, 6)   gain 5   gain 6   gain 4   (kg s/m3; %; points)")
for T in M.TEMPS:
    t = f"{T:.0f}"
    print(f"{t:>4} {B['limit'][T]['base']['x']:14.2f} {B['c2_' + t]:12.3f} {B['gain_a_' + t]:12.3f} {B['gain_b_' + t]:13.3f}"
          f" {B['gain_5_' + t]:9.3f} {B['gain_6_' + t]:8.3f} {B['gain_4_' + t]:8.3f}")
say("**Below about <<t:.0f>> °C the direct oxidation of methane is the larger loss, above it the oxidation of ethane and ethylene.** The "
    "two gains are equal at <<t:.2f>> °C (one root between 700 and 955 °C).", t=B["T_cross"])
say("**How the second group works.** At 830 °C halving the oxidation of ethane alone (step 5) gives <<a:+.3f>> points of ethane and "
    "<<b:+.3f>> of ethylene; halving the oxidation of ethylene alone (step 6) gives <<c:+.3f>> and <<d:+.3f>>. So most of the "
    "effect comes from step 5, which burns no C2: it makes ethylene. It costs yield in two ways. It spends "
    "oxygen, and it feeds step 6. With step 5 halved, steps 5 and 6 together take <<o1:.1f>> % of the oxygen instead of <<o0:.1f>> %; "
    "coupling then makes <<e:.2f>> points more C2, and <<f:.2f>> points less C2 is lost, together the <<g:.2f>> points of the table. "
    "\"Limited by the oxidation of ethane and ethylene\" therefore holds for the C2 sum; whoever wants ethylene should not slow step 5.",
    a=B["split5_ethane"], b=B["split5_ethylene"], c=B["split6_ethane"], d=B["split6_ethylene"], o1=B["o2_56_half5"], o0=B["o2_56_base"],
    e=B["gain5_coupling"], f=B["gain5_burn"], g=B["gain_5_830"])
say("**A third loss is the oxidation of CO (step 4),** which burns no C2 but takes oxygen. Halving it gives <<a:.2f>> points at 750 °C, more than halving steps 5 and 6 there "
    "(<<b:.2f>>), and <<c:.2f>> points at 830 °C. Below <<t:.0f>> °C it is the second loss.", a=B["gain_4_750"], b=B["gain_b_750"], c=B["gain_4_830"], t=B["T_co"])
print("crossing temperature for each alternative; margin = gain (1, 3) minus gain (5, 6), points (sign reversed for rates x 2)")
print(f"{'alternative':<40} {'crossing, C':>11} {'at 700 C':>9} {'at 955 C':>9}")
for lab, listed, t, lo, hi in B["crossings"]:
    print(f"{lab:<40} {t:11.1f} {lo:9.2f} {hi:9.2f}{'' if M.C19[0] <= t <= M.C19[1] else '   outside 780 to 850 C'}")
say("Over the <<n:d>> cases of this table the crossing lies between <<lo:.1f>> and <<hi:.1f>> °C. This is the spread of a list, not a bound: most rows change one thing, "
    "and with ethylene oxidation switched off there is no crossing between 700 and 955 °C. The window 780 to 850 °C was fixed for the first <<m:d>> rows, and they stay inside. "
    "**Three of the further rows miss it:** <<x:.1f>> °C, where step 6 alone is slowed in a set whose step 6 is already 0.187 times the table; <<u:.1f>> °C, with exponent 1 and the CO2 "
    "adsorption constants of steps 1 and 3 raised 2.95 times, which fits Fig. 7 too; and <<v:.1f>> °C, with exponent 1 and steps 1 and 3 at 0.7 times. "
    "Step 6 alone in the table's set crosses at <<y:.1f>> °C.",
    n=len(B["crossings"]), m=sum(r[1] for r in B["crossings"]), lo=B["T_low"], hi=B["T_high"], x=B["T_6alone_slow"], u=B["T_nd1_k"],
    v=B["T_nd1_13"], y=B["T_6alone"])
say("**The change does not rest on one rate.** With the other rates as in Table 3 and one of them slowed, steps 1 and 3 against steps 5 and 6 cross at <<a:.0f>> °C with step 6 at <<f:.3f>> times its rate, "
    "at <<b:.0f>> °C with step 5 at <<f:.3f>> times its rate, and at <<c:.0f>> °C with step 6 at <<g:.2f>> times its rate, against <<t:.0f>> °C in the table. "
    "A slower step 5 moves the change by <<d:.0f>> °C and a slower step 6 by <<e:.0f>> °C; the change remains at <<g:.2f>> times the rate of step 6 and is gone only when step 6 is switched off (above).",
    a=B["T_s6_slow"], b=B["T_s5_slow"], c=B["T_s6_tiny"], f=C0.slow6, g=C0.tiny6, t=B["T_cross"], d=B["T_s5_slow"] - B["T_cross"], e=B["T_s6_slow"] - B["T_cross"])

# %% [markdown]
# ### R2. Do the measured runs support the rate set?
#
# R1 is only as good as Table 3. The lines below are computed with Table 3 unchanged, at the printed temperature. The dashed lines use
# rates changed to give the three ratios of p. 2576 that the table does not give, with the coupling step kept (R3).

# %%
_s = time.time()
KR = M.Kinetics(factors=M.ratio_family(1.0))
RUN = {(k, T): M.StanschPlugFlow(kin, T, n=768).solve().on_faces() for k, kin in (("table", K0), ("ratios", KR)) for T in (830, 700)}
XF = M.StanschPlugFlow(K0, 830, n=768).x_f
fig, ax = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True)
for i, T in enumerate((830, 700)):
    d = DATA["fig2"][DATA["fig2"].T_C == T]
    for j, qs in enumerate((("X_O2", "X_CH4"), ("Y_C2H6", "Y_C2H4+"), ("Y_CO", "Y_CO2"))):
        for q, c in zip(qs, ("C0", "C3")):
            e = d[d.quantity == q]
            ax[i, j].plot(e.contact_time_kg_s_m3, e.value_pct, "o", color=c, ms=5, label=q.replace("_", " "))
            ax[i, j].plot(XF, RUN["table", T][M.QUANT[q]], color=c)
            ax[i, j].plot(XF, RUN["ratios", T][M.QUANT[q]], "--", color=c, lw=0.9)
        ax[i, j].set_title(f"{T} °C")
        ax[i, j].set_ylim(top=1.3 * ax[i, j].get_ylim()[1])
        ax[i, j].legend(fontsize=8, ncol=2, loc="upper left")
    ax[i, 0].set_ylabel("%")
for a in ax[1]:
    a.set_xlabel("contact time, kg s/m³")
fig.suptitle("Fig. 2: symbols measured (DIGITISED), full lines Table 3, dashed lines rates that give the printed ratios")
fig.tight_layout()
plt.show()

# %%
F5 = M.ratio_factors()[5]
SETS = [("Table 3", K0), ("exponent 1 in Eq. 13", M.Kinetics(nd=1.0)), ("exponent n_j in Eq. 13", M.Kinetics(nd="nj")),
        ("Eq. 12 as printed", M.Kinetics(eq12="O2")), ("step 6 x 0.187", M.Kinetics(factors={6: 0.187})),
        ("step 6 off", M.Kinetics(factors={6: 0.0})), ("step 6 x 0.088, gives r6/r8 = 230", M.Kinetics(factors={6: 0.088})),
        ("Ea of steps 1 and 3 as in the text", M.Kinetics(constants={"E1": 68, "E3": 48})), ("dH of step 2 as in the text", M.Kinetics(constants={"H2": -182})),
        ("all three ratios, step 2 kept", KR), ("all three ratios, step 5 kept", M.Kinetics(factors=M.ratio_family(1 / F5))),
        ("only r5/r2 = 5, by step 5", M.Kinetics(factors={5: F5}))]
ERR = {(lab, T): B["errors"][T] if lab == "Table 3" else M.fig2_errors(k, DATA["fig2"], T) for lab, k in SETS for T in (830, 700)}
TIMES["runs, all sets"] = time.time() - _s
print("mean relative error over the runs of Fig. 2 (each marker at its own contact time)")
print(f"{'rate set':<36} {'T':>4} " + " ".join(f"{q:>8}" for q in M.QUANT))
for (lab, T), e in ERR.items():
    print(f"{lab:<36} {T:4d} " + " ".join(f"{e[q]:8.3f}" for q in M.QUANT))
_o = DATA["fig2"].query("quantity == 'X_O2' and T_C == 830 and contact_time_kg_s_m3 < 8.07").sort_values("contact_time_kg_s_m3").iloc[-1]
say("**At 830 °C Table 3 gives the ethane yield within <<a:.3f>> and the methane conversion within <<b:.3f>> on average,** inside the paper's own average "
    "errors of 16 % and 15 % (p. 2573). **Three misses belong next to that.** CO and CO2 are off by <<co:.3f>> and <<co2:.3f>> on average, where the paper prints 14 % for CO2 and, for integral runs, 14 % for CO (its conclusions say an average relative error of less than 22 % for integral data, for conversions and for yields of C2 and carbon oxides, p. 2577). The yield of ethylene plus higher hydrocarbons is <<c:.3f>> too low on average, where the paper says "
    "that most of its ethylene predictions were within 20 %. At 700 °C ethane is off by <<d:.3f>> and methane by <<e:.3f>>, outside the paper's averages: <<k:d>> of the 2 "
    "rules is met there. The oxygen conversion calculated for 700 °C is <<q1:.2f>> and <<q2:.2f>> times the measured one at the two shortest contact times and <<q4:.2f>> to <<q6:.2f>> times at the three longest: "
    "the calculated curve starts too low and keeps rising too long. At 830 °C the oxygen of the rate set is gone at <<x:.1f>> kg s/m³, where the measured conversion at <<xm:.2f>> kg s/m³ is <<xo:.0f>> %. "
    "Uniform temperature is the page's assumption and may contribute to these gaps; the profiles are not printed.",
    a=B["c11_ethane"], b=B["c11_methane"], c=B["c12_ethylene"], d=B["c11b_ethane"], e=B["c11b_methane"], k=B["c11b_met"], x=B["x_ex_830"], xm=_o.contact_time_kg_s_m3, xo=_o.value_pct,
    co=B["co_830"], co2=B["co2_830"], q1=B["xo2_700"][0], q2=B["xo2_700"][1], q4=B["xo2_700"][3], q6=B["xo2_700"][5])
say("**The paper gives other orders of oxygen for 700 and 750 °C.** Fitted per temperature to the differential runs, the order of oxygen adsorption in step 2 is 0.65 at 750 °C and 1.0 at 700 °C; the 0.40 of Table 3 "
    "comes from the many runs above 800 °C (p. 2576). Whether this causes the gaps at 700 °C is not established. With 0.65 at 750 °C and the other constants kept, the two gains of R1 are <<a:.1f>> and <<b:.1f>> points "
    "instead of <<a0:.1f>> and <<b0:.1f>>. Changing the order alone also slows the coupling: with step 2 kept at its Table 3 rate at <<q0:.0f>> to <<q1:.0f>> kPa of O2 the gains are <<ka0:.1f>> to <<ka1:.1f>> and "
    "<<kb0:.1f>> to <<kb1:.1f>> points, close to the table's. So the size is no estimate of the true one; the ranking holds.",
    a=B["order_gain_a"], b=B["order_gain_b"], a0=B["gain_a_750"], b0=B["gain_b_750"], q0=min(C0.keep_kpa), q1=max(C0.keep_kpa),
    ka0=B["order_keep_a"][0], ka1=B["order_keep_a"][1], kb0=B["order_keep_b"][0], kb1=B["order_keep_b"][1])
say("**With the other nine rates as printed, one factor on ethylene oxidation (step 6) fits the 830 °C runs better than the table does:** <<f:.3f>> times the printed rate brings the mean error over methane "
    "conversion and the four carbon yields from <<m0:.3f>> to <<m1:.3f>>. The runs therefore do not single out Table 3. This is why the crossing was computed with a slower step 6 as well "
    "(<<t:.1f>> °C).", f=B["fit6_factor"], m0=B["mean5_830"], m1=B["fit6_error"], t=B["crossings"][9][2])
_off, _tab = ERR["step 6 off", 830], ERR["Table 3", 830]
assert M.mean5(_off) < B["mean5_830"] and M.mean5(ERR["step 6 x 0.088, gives r6/r8 = 230", 830]) < B["mean5_830"]
say("**With the other nine rates as printed, no ethylene oxidation at all fits better too.** With step 6 off the mean error over the same five quantities is <<m:.3f>> against <<m0:.3f>>. "
    "The methane conversion gets worse, <<a0:.3f>> to <<a1:.3f>>, and so does ethane, <<b0:.3f>> to <<b1:.3f>>, both still inside the paper's average errors of 15 % and 16 %; "
    "the gain in the mean comes from ethylene, CO2 and CO. In that set the direct oxidation of methane is the larger loss at every temperature computed from 700 to 955 °C "
    "(smallest margin <<g:.2f>> points, at <<t:.0f>> °C), so there is no crossing.",
    m=M.mean5(_off), m0=B["mean5_830"], a0=_tab["X_CH4"], a1=_off["X_CH4"], b0=_tab["Y_C2H6"], b1=_off["Y_C2H6"],
    g=B["noswitch_margin"], t=B["noswitch_at"])
say("**With the other rates free the runs do not decide.** If steps 1 to 5 are refitted too, by one factor each to the same six runs, the mean error is <<a:.3f>> with step 6 as printed, <<b:.3f>> with <<f:.3f>> times "
    "that rate and <<c:.3f>> without it. The crossing is then at <<ta:.0f>> °C, at <<tb:.0f>> °C, or absent between 700 and 955 °C. These sets test how much freedom the runs leave; they are not proposed as better "
    "kinetics (one factor of each lies near 0.03, the lower limit of the search). They are the best of a few simplex searches (`joint_refit`), so each error is an upper bound. The notebook takes the fitted factors from `REFIT` and recomputes errors and crossings; it does not repeat the search. Table 3 rests on more than these runs: the authors "
    "also studied \"the conversion of ethane and ethylene under OCM conditions\" (p. 2572). None of Figs. 2 to 7 shows ethane or ethylene fed with oxygen.",
    a=B["refit_printed"], b=B["refit_slow"], c=B["refit_off"], f=C0.slow6, ta=B["refit_T_printed"], tb=B["refit_T_slow"])
_d830 = DATA["fig2"].copy()
_x = _d830[(_d830.T_C == 830) & (_d830.quantity == "X_CH4")].sort_values("contact_time_kg_s_m3").value_pct.to_numpy()
_i = _d830[(_d830.T_C == 830) & (_d830.quantity == "Y_C2H4+")].sort_values("contact_time_kg_s_m3").index
_d830.loc[_i, "value_pct"] = _d830.loc[_i, "value_pct"].to_numpy() - 0.03 * _x
say("Taking a C3+ selectivity of 3 % off the measured ethylene+ lowers the 830 °C miss from <<a:.2f>> to <<b:.2f>>.",
    a=B["c12_ethylene"], b=M.fig2_errors(K0, _d830, 830)["Y_C2H4+"])

# %% [markdown]
# ### R3. The quoted ratios, and two slips that would explain them
#
# On p. 2576 the paper gives one complete gas composition at 800 °C and five rate ratios "calculated at selected conditions".
# They can be recomputed from Table 3 with a calculator; no reactor model is needed.

# %%
print("ratio     Table 3   corners (half a unit; 1.0 orders held)          printed   factor between corner and print")
for k in M.PRINTED:
    a, b = M.PAIRS[k]
    q = M.ratios()[k]
    print(f"{k:7s} {q:9.4g}   [{M.corner(a, b, sign=-1):.4g}, {M.corner(a, b):.4g}]".ljust(62)
          + f"{M.PRINTED[k][0]:7g}   " + (f"{B['miss'][k]:.3g}" if k in M.WRONG else "inside"))
print("pairs of steps 2, 5, 6, 8: factor between the printed ratio and Table 3:",
      ", ".join(f"r{b}/r{a} {v:.3g}" for (a, b), v in B["pairs"].items()))
print("one printed input free, smallest worst factor over the four ratios:",
      "; ".join(f"{k} {v:.3g}" for v, k, _ in B["single"][:4]))
_n8 = np.log(M.ratios()["r6/r8"] / 230) / np.log(M.STATE["H2O"])
say("**Three of the five ratios do not follow from Table 3.** It gives <<a:.3f>>, <<b:.3f>> and <<c:.0f>> where the paper prints 5, 42 and 230. Rounding does not "
    "bridge this: at the worst rounding corner a factor <<m:.2f>> remains, with the orders printed as \"0\" and \"1.0\" for water in step 8, methane in step 2 and "
    "CO in step 4 taken as exact. If the 1.0 of step 2 is moved by half a digit too, r5/r2 still misses by a factor <<m2:.1f>>. "
    "If the printed zero order in water of step 8 were really <<n:.2f>>, r6/r8 would be 230.",
    a=B["r5_r2"], b=B["r6_r2"], c=B["r6_r8"], m=B["c1_miss"], n=_n8, m2=M.corner_miss("r5/r2", extra={"m2": 0.05}))
say("**No single input repairs all of them.** One input at a time was set free: constants by factors of 1e-6 to 1e6, energies by ±150 kJ/mol, orders from -1 to 4 (the zero order of step 8 included), "
    "pressures by 1e-4 to 1e4, the temperature from 500 to 2000 K. The best choice still leaves one ratio off by a factor <<s:.2f>> (a temperature); the best constant leaves <<k:.2f>>. "
    "Among steps 2, 5, 6 and 8 every pair disagrees, by a factor <<p:.2f>> or more, so if the printed ratios were right at most one of these four rates in the table could be.",
    s=B["c4_single"], k=B["c4_constant"], p=B["c3_pair"])
say("**One agrees:** CO oxidation over shift is <<d:.2f>> (printed 15). The fifth, 1121 for ethane oxidation over gas-phase dehydrogenation, needs the gas volume, which is not printed; it follows for "
    "<<v:.3f>> cm³/g, a plausible value. Per unit of partial pressure ethane and ethylene are converted <<x:.1f>> and <<y:.1f>> times as fast as methane at this state (methane in steps 1, 2 and 3 together), so the paper's statement that they "
    "\"can be converted much easier\" than methane (p. 2576) holds with Table 3 too.", d=B["r4_r9"], v=B["vg_1121"], x=B["conv_c2h6"], y=B["conv_c2h4"])

# %%
print("readings scanned, one choice from each line:")
for k, v in M.READING_AXES.items():
    print(f"  {k}: {', '.join(map(str, v))}")
say("**A reconstruction, not a finding about what was done.** Two slips would give the three printed values. With the pressures in the adsorption terms in kPa, while the constants stay per Pa, "
    "Table 3 gives <<a:.2f>> and <<b:.1f>> for the first two ratios. With the two orders of step 8 exchanged it gives <<c:.1f>> for r6/r8. The two do not work together in one calculation "
    "(r6/r8 is then <<d:.0f>>), and the exchange is not the only repair of r6/r8, as the order <<n8:.2f>> above shows. The scan was made after the misfit was known: of <<n:d>> combinations of readings, <<i:d>> come "
    "within a factor 1.15 of the first two ratios, <<j:d>> within 5 % of the third, and <<k:d>> do both. The best combination still leaves one of the four ratios off by a factor <<w:.2f>>. "
    "Whether either slip was made cannot be known from the paper.",
    a=B["slip_r5_r2"], b=B["slip_r6_r2"], c=B["slip_r6_r8"], d=B["both_r6_r8"], n8=_n8, n=B["readings"], i=B["near_pair"], j=B["near_r8"], k=B["near_all"], w=B["c22_best"])
say("**The measured runs reject both slips as kinetics.** With kPa in the adsorption terms the ethane yield at 830 °C is off by <<e:.2f>> on average (table: <<e0:.2f>>). With the exchanged orders the carbon "
    "oxides of Fig. 4 are <<f:.2f>> to <<g:.2f>> times the measured ones (table: <<f0:.2f>> to <<g0:.2f>>, on the total-carbon basis that R5 chooses).",
    e=B["c23_ethane"], e0=B["c11_ethane"], f=B["c23_fig4_min"], g=B["c23_fig4_max"], f0=B["c15_min"], g0=B["c15_max"])

# %% [markdown]
# **A test without reactor model and without Table 3.** The composition of p. 2576 lies on the 830 °C run of Fig. 2, between the
# exits at 1.75 and 3.6 kg s/m³ (the water of these exits comes from the oxygen balance). Between these exits the measured ethane and ethylene both still grow. With $r_5/r_2 = 5$ ethane would
# be consumed five times faster than it is made, and with $r_6/r_5 = 42/5$ ethylene too would disappear.

# %%
_a, _b = (M.run_state(DATA["fig2"], i) for i in (0, 1))
print("kPa                " + " ".join(f"{s:>7}" for s in M.STATE))
for lab, d in (("exit at 1.75", _a), ("printed, p. 2576", M.STATE), ("exit at 3.6", _b)):
    print(f"{lab:<18} " + " ".join(f"{d[s] / 1e3:7.2f}" for s in M.STATE))
_low = M.net_formation(DATA["fig2"], 0.1, 0.05)
_r2 = 1e3 * M.step_rates(M.table_constants(), M.STATE_T, M.STATE | M.UNPRINTED)[2]
say("<<n:d>> of the 6 printed pressures lie between the exits at 101.325 kPa; this holds for a total pressure from <<lo:.2f>> to <<hi:.2f>> kPa. The measured net formation is <<a:.3f>> mol/(kg s) of ethane and "
    "<<b:.3f>> of ethylene (at least <<a1:.3f>> and <<b1:.3f>> with the reading errors at their worst). The printed ratios with the table's coupling rate would give <<c:.2f>> and <<d:.1f>>. Table 3 has "
    "the measured signs at every rounding corner if the coupling step is exactly first order in methane, as Eq. 12 prints it (with 0.95 the corner of r5/r2 is <<c2:.2f>>): ethane is made faster than it is consumed (margin <<e:.2f>>), and so is ethylene (margin <<f:.2f>>). The state is at 800 °C and the runs at "
    "830 °C; to bring $r_5/r_2$ from 5 to below 1 over these 30 K would take an activation-energy difference of <<g:.0f>> kJ/mol, against <<h:d>> between steps 2 and 5 in the table.",
    n=B["c5_count"], lo=B["p_low"] / 1e3, hi=B["p_high"] / 1e3, a=B["c6_ethane"], b=B["c6_ethylene"], a1=_low[0], b1=_low[1], c=-4 * _r2, d=-37 * _r2,
    c2=M.corner(5, 2, extra={"m2": 0.05}), e=B["c7_ethane"], f=B["c7_ethylene"], g=np.log(5) * M.R / (1 / 1073.15 - 1 / 1103.15) / 1e3, h=M.TABLE3[2][1] - M.TABLE3[5][1])
say("**Other conditions do not rescue the printed ratios.** For sets that give all three, with the coupling rate multiplied by 1e-4 to 3, temperature from 650 to 1050 °C, 100 or 130 kPa and a gas volume of 0.1 or 10 cm³/g, "
    "the largest C2 yield at 25 kg s/m³ is <<a:.2f>> %, where the run at 830 °C gave <<m:.2f>> %. A coupling rate 30 times the table's gives <<a30:.1f>> %.",
    a=B["c13_c2"], m=float(_f["Y_C2H6"][4] + _f["Y_C2H4+"][4]), a30=M.largest_c2([M.ratio_family(30.0)])[0])
_t = M.box_ceiling(K0)
say("$r_5/r_2 = 5$ alone already caps ethane. Over the feeds and temperatures of Table 2 the largest ethane yield is <<a:.2f>> % if step 5 is raised and <<b:.2f>> % if step 2 is lowered. Table 3 reaches <<t:.1f>> %, and the "
    "authors' own calculated values in Fig. 9c go up to <<s:.1f>> %.",
    a=B["c14_r5up"], b=B["c14_r2down"], t=_t[0], s=DATA["fig9"].Y_C2H6_sim_pct.max())

# %% [markdown]
# ### R4. The two open readings of the rate equations
#
# Formation rates at low conversion (Figs. 5 to 7) test the first steps alone. The table compares them with the rates at the inlet
# and, because the runs reached up to 35 % oxygen conversion (p. 2572), with the mean over a plug flow up to that conversion.

# %%
_R = {(lab, x): M.rate_scores(k, DATA, x) for lab, k, x in (("inlet", K0, 0.0), ("to X_O2 = 0.35", K0, 0.35), ("inlet, Eq. 12 as printed", M.Kinetics(eq12="O2"), 0.0),
                                                           ("inlet, exponent 1", M.Kinetics(nd=1.0), 0.0))}
print("calculated over measured rate: geometric mean [smallest, largest]")
print(f"{'':28}" + "".join(f"{lab:>27}" for lab, _ in _R))
for key in _R["inlet", 0.0]:
    print(f"{key[0]} {key[1]:6s} {key[2]} C (n = {_R['inlet', 0.0][key][3]})".ljust(28)
          + "".join(f"{v[key][0]:11.2f} [{v[key][1]:.2f}, {v[key][2]:.2f}]".rjust(27) for v in _R.values()))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
for a, fg, key, st, xl in ((ax[0], "fig6", "p_O2_kPa", lambda v: (70.0, v, 0.0), "O2 pressure, kPa (70 kPa CH4)"),
                           (ax[1], "fig7", "p_CO2_kPa", lambda v: (51.0, 7.3, v), "CO2 pressure, kPa (51 kPa CH4, 7.3 kPa O2)")):
    d = DATA[fg][DATA[fg].T_C == 800]
    g = np.linspace(0.05, d[key].max() * 1.03, 80)
    for q, i, c in (("R_C2+", 0, "C2"), ("R_COx", 1, "C0")):
        e = d[d.quantity == q]
        a.plot(e[key], e.rate_mol_kg_s, "o", color=c, label=f"{q.replace('_', ' ')}, measured")
        a.plot(g, [M.differential_rates(K0, 800, st(v))[i] for v in g], color=c, label="Table 3, inlet")
        k = M.Kinetics(eq12="O2") if i == 0 else M.Kinetics(nd=1.0)
        a.plot(g, [M.differential_rates(k, 800, st(v))[i] for v in g], "--", color=c, lw=1, label="Eq. 12 as printed" if i == 0 else "exponent 1")
    a.set(xlabel=xl, ylabel="rate, mol/(kg s)", title=f"Fig. {fg[-1]} (DIGITISED), 800 °C")
ax[1].legend(fontsize=7)
ax[1].set_ylim(top=1.35 * ax[1].get_ylim()[1])
fig.tight_layout()
plt.show()
_kf = M.adsorption_factor_for_fall(M.Kinetics(nd=1.0), B["c9_measured"])
_q2 = ("fig6", "R_C2+", 800)
say("**Eq. 12 takes CO2 in its last term.** From the lowest to the highest CO2 pressure of Fig. 7 the measured C2 rate falls to <<a:.3f>> of its first value and the page's form to <<b:.3f>>. The printed form contains no "
    "CO2 pressure, so it cannot fall whatever its constants. At 700 °C the printed form is <<p:.1f>> times the measured C2 rates of Fig. 7 (the page's form <<p0:.1f>> times) and misses the ethane yield of Fig. 2 by "
    "<<e:.2f>> on average (<<e0:.2f>>). Without CO2 in the feed (Figs. 5 and 6) the two forms are nearly equal.",
    a=B["c8_measured"], b=B["c8_fall"], p=_R["inlet, Eq. 12 as printed", 0.0]["fig7", "R_C2+", 700][0], p0=_R["inlet", 0.0]["fig7", "R_C2+", 700][0],
    e=ERR["Eq. 12 as printed", 700]["Y_C2H6"], e0=ERR["Table 3", 700]["Y_C2H6"])
_e1 = M.run(replace(C0, kin=M.Kinetics(nd=1.0)), ("rates",), DATA)
say("**With the printed constants exponent 2 in Eq. 13 comes closest to Fig. 7, but the figure alone does not fix it.** The COx rate falls to <<a:.3f>> (measured) and to <<b:.3f>> with exponent 2 or <<c:.3f>> with exponent 1. With CO2 adsorption constants of steps 1 and 3 that are "
    "<<k:.1f>> times the printed ones, exponent 1 gives the measured fall too. The choice belongs to Table 3 as printed. With exponent 1 the crossing of R1 moves to <<t:.1f>> °C.",
    a=B["c9_measured"], b=B["c9_fall"], c=_e1["c9_fall"], k=_kf, t=B["crossings"][5][2])
say("**The size of the coupling rate.** At 800 °C in Fig. 6 the table gives <<a:.2f>> times the measured C2 rate at the inlet composition and <<b:.2f>> times as a mean up to 35 % oxygen conversion. At 700 °C the C2 rates are <<c:.1f>> to <<d:.1f>> times too high in Figs. 5 and 6 "
    "(means at the inlet; <<e:.2f>> to <<f:.2f>> as means up to 35 %).", a=B["c10_r2"], b=_R["to X_O2 = 0.35", 0.35][_q2][0],
    **{n: fn(_R[lab][k][0] for k in (("fig5", "R_C2+", 700), ("fig6", "R_C2+", 700))) for n, fn, lab in
       (("c", min, ("inlet", 0.0)), ("d", max, ("inlet", 0.0)), ("e", min, ("to X_O2 = 0.35", 0.35)), ("f", max, ("to X_O2 = 0.35", 0.35)))})
say("**At 700 °C the measured runs do not agree with each other either.** The first point of Fig. 2 (70 % CH4, 10 % O2, <<x:.0f>> % oxygen conversion) corresponds to mean rates of <<a:.3f>> mol/(kg s) for C2 and <<b:.2f>> for "
    "COx; Fig. 6 gives <<c:.3f>> and <<d:.2f>> at 70 kPa CH4 and <<p:.1f>> kPa O2. That is a factor <<f:.1f>> and <<g:.1f>>, with the rates of Fig. 2 taken at the mean <<tm:.2f>> kg s/m³ of the six markers of the run (read at <<t0:.2f>> to <<t1:.2f>>; reading error about 0.1). "
    "Table 3 lies between the two, with <<h:.3f>> and <<i:.2f>> as means up to the same oxygen conversion. The total pressure of the run is chosen (<<pt:.0f>> kPa), and the factor depends on it. The cause is "
    "not established.", x=B["first_x_o2"], tm=B["fig2_tau"], t0=B["fig2_tau_min"], t1=B["fig2_tau_max"], pt=C0.P / 1e3, a=B["fig2_c2"], b=B["fig2_cox"], c=B["fig6_c2"], d=B["fig6_cox"], p=B["fig6_p"], f=B["fig2_over_fig6"], g=B["fig2_over_fig6_cox"], h=B["table_c2"], i=B["table_cox"])
print("other values that the text prints differently from Table 3 (scores in the table of R2): Ea of steps 1 and 3 exchanged (p. 2576: 48 for CO, 68 for CO2);")
print("CO2 adsorption enthalpy of step 2 as -182 instead of -186 kJ/mol (p. 2577)")

# %% [markdown]
# ### R5. Steam reforming of ethylene, the one step Fig. 2 does not feel

# %%
_d = DATA["fig4"]
_m4 = (_d.Y_CO_pct + _d.Y_CO2_pct).to_numpy()
_eth = M.fig4_cox(K0, _d, "ethylene") / _m4
print("contact time, T: CO + CO2 measured (%), Table 3 over measured on total carbon and on ethylene carbon")
for x, T, m, a, b in zip(_d.contact_time_kg_s_m3, _d.T_C, _m4, B["fig4"], _eth):
    print(f"  {x:5d} {T} C: {m:4.1f}   {a:5.2f}   {b:5.2f}")
_x3 = {T: M.ethane_pyrolysis(T) for T in (800, 850, 880)}
_g3 = DATA["fig3"][(DATA["fig3"].quantity == "X_C2H6") & (DATA["fig3"].bed == "gas phase")].set_index("T_C").value_pct
say("Table 3 gives <<a:.2f>> to <<b:.2f>> times the measured carbon oxides of Fig. 4, over a yield range of a factor five. The basis of the yields is not printed; total carbon is CHOSEN because it fits. On ethylene carbon the table would "
    "be <<c:.2f>> to <<d:.2f>> times too high, and the printed r6/r8 = 230, which needs a faster step 8 (or a slower step 6), would be further off. A slower step 6 alone (0.088 times) also gives r6/r8 = 230 and fits the 830 °C runs of Fig. 2 better than the table (mean error <<g:.3f>> against <<h:.3f>>), "
    "but makes r6/r2 worse. So the runs side with the table on r5/r2 and r6/r2; on r6/r8 they do not decide.",
    a=B["c15_min"], b=B["c15_max"], c=_eth.min(), d=_eth.max(), g=M.mean5(ERR["step 6 x 0.088, gives r6/r8 = 230", 830]), h=B["mean5_830"])
say("Fig. 3, ethane without oxygen, depends on the gas volume and is not scored: with 0.37 cm³/g step 7 converts <<a:.0f>>, <<b:.0f>> and <<c:.0f>> % at 800, 850 and 880 °C, where the quartz bed gave "
    "<<d:.0f>>, <<e:.0f>> and <<f:.0f>> %. Those runs would need a larger gas volume or a faster step 7. For R1 this matters little: a gas volume of 1.6 cm³/g moves the crossing by <<g:.2f>> °C.",
    a=_x3[800], b=_x3[850], c=_x3[880], d=_g3[800], e=_g3[850], f=_g3[880], g=abs(B["crossings"][4][2] - B["T_cross"]))

# %% [markdown]
# ## Validation
#
# **The two routes against each other.** The pymrm route is compared with the check table at 830 °C and 25 kg s/m³ on three grids, and
# its largest C2 yields with the second route for the gains of R1.

# %%
print("yield at 25 kg s/m3   order from three grids   order against the check value   extrapolated / check value - 1")
for i, q in enumerate(M.LADDER_Q):
    print(f"  {q:<18} {B['orders'][i]:12.3f} {B['orders_ref'][i]:24.3f} {B['limit_dev'][i]:28.1e}")
say("The scheme is first order, as upwind convection must be. The window [0.9, 1.1] applies to the order from the three grids alone; the order against the check value is shown for comparison. Extrapolated values agree with the table within "
    "<<a:.0e>> (threshold 2e-4). On the 768 cells used for the figures the error is at most <<e:.2f>> % of a yield. The six gains of R1 from the pymrm route (largest C2 yield over contact time, extrapolated from 384 and 768 cells) agree with the "
    "second route within <<g:.0e>> points.", a=1e-5, e=np.ceil(1e4 * B["err768"]) / 100, g=1e-3)
assert B["c17_limit"] < 1e-5 and B["fv_gain_gap"] < 1e-3
print(f"(here: largest extrapolated deviation {B['c17_limit']:.1e}, largest gap in a gain {B['fv_gain_gap']:.1e} points)")
_v0 = M.StanschPlugFlow(K0, 830).solve().at(25.0)
for d in (1.0, 0.1, 0.001):
    _v = M.StanschPlugFlow(K0, 830, delta=d).solve().at(25.0)
    print(f"smoothing pressure {d:g} Pa instead of 0.01 Pa changes the yields by at most "
          f"{10.0 ** np.ceil(np.log10(max(abs(_v[q] / _v0[q] - 1) for q in M.LADDER_Q))):.0e} (relative)")
say("**What the check table tests.** Its plug-flow rows use the same independent variable as `OxygenMarch`, and its rate rows the same equations, so for these they guard the transcription only. The independent test of the discretisation is the pymrm route "
    "against them. Both share the assumptions listed above.")
say("**The C2 yield is largest at exhaustion.** Along the <<n:d>> marches of the table in R1 it is nowhere above its end value by more than 1e-6 points (here <<d:.0e>>). After exhaustion only steam reforming changes the C2 sum, downwards.",
    n=len(M.TEMPS) * 5, d=B["c2_drop"])
_el = np.abs(M.NU @ M.ELEMENTS.T).max()
say("**Identities (they hold by construction and test the coding only).** All ten reactions conserve C, H and O exactly (largest imbalance <<e:g>>). The pymrm solution keeps the carbon flow constant to below 1e-10 (here <<c:.0e>>).",
    e=_el, c=B["carbon"])

# %% [markdown]
# ### Claims and break table
#
# The thresholds were set by the plan of this page with its trial values known, so a pass is a regression guard and not a blind
# prediction. Two of the plan's rules are not met, and three further rows of R1 miss their window; the table says so.

# %%
RULES = [  # (id, what, value, lower, upper)
    ("C1", "three ratios beyond rounding: smallest factor", B["c1_miss"], 3, None), ("C2", "r4/r9 rounds to 15", B["r4_r9"], 14.5, 15.5),
    ("C3", "all six pairs of rates: smallest factor", B["c3_pair"], 5, None), ("C4", "one input free: smallest worst factor", B["c4_single"], 3, None),
    ("C5", "printed pressures inside the run, of 6", B["c5_count"], 6, 6), ("C6", "net formation of C2H6, mol/(kg s)", B["c6_ethane"], 0.05, None),
    ("C6", "net formation of C2H4+, mol/(kg s)", B["c6_ethylene"], 0.05, None), ("C7", "sign for C2H6 at the worst corner", B["c7_ethane"], 0, None),
    ("C7", "sign for C2H4 at the worst corner", B["c7_ethylene"], 0, None), ("C8", "fall of r2 over measured, Fig. 7", B["c8_ratio"], 0.8, 1.25),
    ("C9", "fall of COx over measured, Fig. 7", B["c9_ratio"], 0.8, 1.25), ("C10", "r2 over measured, Fig. 6, 800 C", B["c10_r2"], 0.6, 1.6),
    ("C11", "ethane error, 830 C", B["c11_ethane"], None, 0.16), ("C11", "methane error, 830 C", B["c11_methane"], None, 0.15),
    ("C11b", "ethane error, 700 C", B["c11b_ethane"], None, 0.16), ("C11b", "methane error, 700 C", B["c11b_methane"], None, 0.15),
    ("C12", "ethylene error, 830 C (paper: mostly within 0.20)", B["c12_ethylene"], None, 0.20),
    ("C13", "largest C2 yield, sets with the ratios, %", B["c13_c2"], None, 6.4), ("C14", "largest ethane yield, step 5 raised, %", B["c14_r5up"], None, 2),
    ("C14", "largest ethane yield, step 2 lowered, %", B["c14_r2down"], None, 2), ("C15", "COx over measured, Fig. 4, smallest", B["c15_min"], 0.5, 2),
    ("C15", "COx over measured, Fig. 4, largest", B["c15_max"], 0.5, 2), ("C16", "largest |order - 1|", B["c16_order"], None, 0.1),
    ("C17", "extrapolated yields against the check values", B["c17_limit"], None, 2e-4), ("C18", "margin at 750 C, points", B["c18_low"], 2, None),
    ("C18", "margin at 900 C, points", B["c18_high"], None, -2), ("C19", "crossing, lowest of the listed rows, C", B["c19_low"], *M.C19),
    ("C19", "crossing, highest of the listed rows, C", B["c19_high"], *M.C19), ("C19+", "step 6 alone, table, C", B["T_6alone"], *M.C19),
    ("C19+", "step 6 alone, step 6 x 0.187, C", B["T_6alone_slow"], *M.C19),
    ("C19+", "exponent 1, K of steps 1 and 3 x 2.95, C", B["T_nd1_k"], *M.C19), ("C19+", "exponent 1, steps 1 and 3 x 0.7, C", B["T_nd1_13"], *M.C19), ("C20", "kPa slip: factor to 5 and 42", B["c20_kpa"], None, 1.15),
    ("C21", "exchanged orders: deviation from 230", B["c21_exchange"], None, 0.05), ("C22", "best reading: worst factor", B["c22_best"], 3, None),
    ("C23", "kPa slip: ethane error (rejected above 0.16)", B["c23_ethane"], 0.16, None),
    ("C23", "exchanged orders: COx, smallest (rejected above 2)", B["c23_fig4_min"], 2, None)]
MISSED = [r for r in RULES if not ((r[3] is None or r[2] >= r[3]) and (r[4] is None or r[2] <= r[4]))]
print(f"{'':5} {'quantity':<52} {'value':>9}  rule")
for r in RULES:
    lim = " and ".join(s for s in (f">= {r[3]:g}" if r[3] is not None else "", f"<= {r[4]:g}" if r[4] is not None else "") if s)
    val = f"{r[2]:9.4g}" if r[0] != "C17" else "  < 1e-05"
    print(f"{r[0]:5} {r[1]:<52} {val}  {lim}{'   NOT MET' if r in MISSED else ''}")
print(f"{len(RULES) - len(MISSED)} of {len(RULES)} rows met; not met: {', '.join(sorted({r[0] for r in MISSED}))}")

# %%
def V(r):
    """Options of a value claim with relative tolerance ``r``."""
    return dict(rtol=r)


CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_miss", "bound", dict(min=3, basis=CH, note="corner factor; m2, m4, n8 held exact")), ("c1_miss_value", "value", V(1e-6)),
    ("r5_r2", "value", V(1e-9)), ("r6_r2", "value", V(1e-9)), ("r6_r8", "value", V(1e-9)),
    ("r4_r9", "bound", dict(min=14.5, max=15.5, basis=CH, note="printed 15")), ("c3_pair", "bound", dict(min=5, basis=CH, note="factor, smallest over six pairs")),
    ("c4_single", "bound", dict(min=3, basis=CH, note="one printed input free at a time")),
    ("c5_count", "exact", dict(margin=B["c5_margin"], min_margin=0.005, note="of 6; margin relative in total pressure; DIGITISED")),
    ("p_high", "value", V(1e-6)),
    ("c6_ethane", "bound", dict(min=0.05, basis=CH, note="mol/(kg s), DIGITISED Fig. 2")), ("c6_ethylene", "bound", dict(min=0.05, basis=CH, note="mol/(kg s), DIGITISED Fig. 2")),
    ("c7_ethane", "bound", dict(min=0, basis="theory", note="1 - r5/r2, worst corner")), ("c7_ethylene", "bound", dict(min=0, basis="theory", note="1 - r6/r5, worst corner")),
    ("c8_ratio", "bound", dict(min=0.8, max=1.25, basis=CH, note="DIGITISED Fig. 7")), ("c9_ratio", "bound", dict(min=0.8, max=1.25, basis=CH, note="DIGITISED Fig. 7")),
    ("c10_r2", "bound", dict(min=0.6, max=1.6, basis=CH, note="DIGITISED Fig. 6")),
    ("c11_ethane", "bound", dict(max=0.16, basis=CH, note="the paper's average error; DIGITISED Fig. 2")), ("c11_ethane_value", "value", V(1e-3)),
    ("c11_methane", "bound", dict(max=0.15, basis=CH, note="the paper's average error; DIGITISED Fig. 2")),
    ("c11b_met", "exact", dict(margin=B["c11b_margin"], min_margin=0.01, note="RECORDED MISS: rules of C11 met at 700 C, of 2")),
    ("c11b_ethane", "value", V(1e-3)), ("c11b_methane", "value", V(1e-3)),
    ("c12_ethylene", "bound", dict(min=0.20, basis=CH, note="RECORDED MISS: mean error above the paper's 0.20")), ("c12_ethylene_value", "value", V(1e-3)),
    ("fit6_factor", "value", V(0.02)), ("fit6_error", "value", V(1e-3)),
    *[(n, "value", V(1e-3)) for n in ("co_830", "co2_830", "xo2_700_1", "xo2_700_2", "xo2_700_4", "xo2_700_6")],
    ("fig2_over_fig6", "value", V(1e-6)), ("conv_c2h6", "value", V(1e-6)), ("conv_c2h4", "value", V(1e-6)),
    *[(f"refit_{n}", "value", V(5e-3)) for n in ("printed", "slow", "off")],
    ("refit_spread", "bound", dict(max=0.02, basis=CH, note="largest minus smallest mean error of the three refitted sets")),
    ("refit_T_printed", "value", V(1e-4)), ("refit_T_slow", "value", V(1e-4)),
    ("refit_off_margin", "bound", dict(min=0, basis=CH, note="points; as noswitch_margin, steps 1 to 5 refitted")),
    ("order_gain_a", "value", V(1e-4)), ("order_gain_b", "value", V(1e-4)),
    ("c13_c2", "bound", dict(max=6.4, basis=CH, note="half the measured C2 yield")), ("c13_c2_value", "value", V(5e-3)),
    ("c14_r5up", "bound", dict(max=2, basis=CH, note="%, box of Table 2; a quarter of what Table 3 reaches")),
    ("c14_r2down", "bound", dict(max=2, basis=CH, note="%, box of Table 2; a quarter of what Table 3 reaches")),
    ("c15_min", "bound", dict(min=0.5, max=2, basis=CH, note="total carbon, DIGITISED Fig. 4")), ("c15_max", "bound", dict(min=0.5, max=2, basis=CH, note="total carbon, DIGITISED Fig. 4")),
    ("c16_order", "bound", dict(max=0.1, basis=CH, note="order from three grids, first order expected")),
    ("c17_limit", "bound", dict(max=2e-4, basis=CH, note="extrapolated pymrm yields against the check values")),
    ("fv_gain_gap", "bound", dict(max=0.02, basis=CH, note="points; pymrm against the oxygen route")),
    ("c18_low", "bound", dict(min=2, basis=CH, note="points, 750 C")), ("c18_high", "bound", dict(max=-2, basis=CH, note="points, 900 C")),
    *[(f"gain_{g}_{t}", "value", V(1e-4)) for t in (750, 830, 900) for g in "ab"],
    ("gain_5_830", "value", V(1e-4)), ("gain_6_830", "value", V(1e-4)),
    ("gain_4_750", "value", V(1e-4)), ("gain_4_830", "value", V(1e-4)), ("T_co", "value", V(1e-4)), ("c2_830", "value", V(1e-6)),
    ("noswitch_margin", "bound", dict(min=0, basis=CH, note="points; smallest gain (1, 3) minus gain (5, 6), 700 to 955 C, step 6 off")),
    *[(n, "value", V(1e-4)) for n in ("split5_ethane", "split5_ethylene", "split6_ethane", "split6_ethylene", "gain5_coupling", "gain5_burn")],
    ("T_cross", "value", V(1e-5)), ("c19_low", "bound", dict(min=780, max=850, basis=CH, note="C, listed alternatives")),
    ("c19_high", "bound", dict(min=780, max=850, basis=CH, note="C, listed alternatives")), ("T_low", "value", V(1e-4)), ("T_high", "value", V(1e-4)),
    ("T_6alone", "value", V(1e-4)),
    ("T_s6_slow", "value", V(1e-4)), ("T_s5_slow", "value", V(1e-4)), ("T_s6_tiny", "value", V(1e-4)),
    ("c19_extra_inside", "exact", dict(margin=B["c19_extra_margin"], min_margin=1.0, note="RECORDED MISS: further alternatives inside 780 to 850 C, of 9")),
    ("c20_kpa", "bound", dict(max=1.15, basis=CH, note="reconstruction")), ("c21_exchange", "bound", dict(max=0.05, basis=CH, note="reconstruction")),
    ("c22_best", "bound", dict(min=3, basis=CH, note="1458 readings")), ("c23_ethane", "bound", dict(min=0.16, basis=CH, note="kPa slip, DIGITISED Fig. 2")),
    ("c23_fig4_min", "bound", dict(min=2, basis=CH, note="exchanged orders, DIGITISED Fig. 4")),
    ("c2_drop", "bound", dict(max=1e-6, basis="tolerance", note="points; C2 yield is largest at exhaustion")),
]


def derive(r):
    """Results with the value claims that repeat a verdict's number."""
    return r | {n: r[n[:-6]] for n, _, _ in SPEC if n.endswith("_value") and n[:-6] in r}


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)
claims.bound("carbon_fv", B["carbon"], max=1e-10, basis="identity", structural=True, note="carbon flow constant along the pymrm solution")
claims.bound("elements", _el, max=0.0, basis="identity", structural=True, note="C, H and O balance of the ten reactions")
for lit, name in (("814", "T_cross"), ("767", "refit_T_printed"), ("0.19", "fit6_factor"), ("4.3", "gain_a_750"), ("0.5", "gain_a_900"), ("0.3", "gain_b_750"), ("3.9", "gain_b_900"), ("840", "refit_T_slow"),
                  ("0.49", "r5_r2"), ("0.16", "r6_r2"), ("2616", "r6_r8")):
    claims.says(lit, name)
assert 766 <= B["T_low"] and B["T_high"] <= 866

# %%
_t3, _fr = M.table_constants(), M.ratio_factors()


def k0(**f):
    """Table 3 with pre-exponential factors multiplied: ``k0(k5=2.0)``."""
    return M.Kinetics(constants={k: _t3[k] * v for k, v in f.items()})


ROWS = [  # (label, configuration, studies rerun)
    ("k0 of steps 5, 6, 8 set to give the printed ratios", replace(C0, kin=k0(k5=_fr[5], k6=_fr[6], k8=_fr[8])), ("ratios",)),
    ("k0 of step 5 typed as 1.7", replace(C0, kin=k0(k5=10.0)), ("ratios",)),
    ("only steps 6 and 8 set to give the ratios", replace(C0, kin=k0(k6=_fr[6], k8=_fr[8])), ("single",)),
    ("exponent 1 in Eq. 13", replace(C0, kin=M.Kinetics(nd=1.0)), ("ratios", "slips", "rates", "runs", "fit", "limit")),
    ("total pressure 130 kPa", replace(C0, P=130e3), ("sign",)),
    ("runs at 1.75 and 7.65 taken as the bracket", replace(C0, run_pair=(0, 2)), ("sign",)),
    ("net formation from the printed ratios", replace(C0, formation="printed ratios"), ("sign",)),
    ("Eq. 12 as printed (enthalpy and pressure of O2)", replace(C0, kin=M.Kinetics(eq12="O2")), ("rates", "runs")),
    ("step 2 divided by 10.2", replace(C0, kin=M.Kinetics(factors={2: 1 / F5})), ("rates",)),
    ("all three ratios, step 2 kept", replace(C0, kin=KR), ("runs", "limit")),
    ("only step 5 raised, x 10.2", replace(C0, kin=M.Kinetics(factors={5: F5}), rescue_only5=True), ("runs", "rescue")),
    ("ceiling computed with Table 3 itself", replace(C0, capped=False, table_ceiling=_t), ("cap",)),
    ("step 8 x 11.4", replace(C0, kin=M.Kinetics(factors={8: _fr[8] / _fr[6]})), ("fig4",)),
    ("step 8 / 11.4", replace(C0, kin=M.Kinetics(factors={8: _fr[6] / _fr[8]})), ("fig4",)),
    ("pymrm route only: finest grid not nested", replace(C0, x1_finest=0.3), ("ladder",)),
    ("pymrm route only: step 5 uses 1 O2", replace(C0, o2_step5=1.0), ("ladder", "fv_gain")),
    ("steps 1 and 3 x 0.3", replace(C0, kin=M.Kinetics(factors={1: 0.3, 3: 0.3})), ("limit", "crossing")),
    ("sensitivity: step 6 as in Table 3, not off", replace(C0, off6=1.0), ("noswitch", "refit")),
    ("joint refit left out: steps 1 to 5 as printed", replace(C0, refit=False), ("refit",)),
    ("order 0.40 kept in step 2 at 750 C", replace(C0, n2_750=0.40), ("order750",)),
    ("C2 rate of Fig. 2 counted in carbon", replace(C0, per_c2=1), ("first_point",)),
    ("steps 1 and 3 x 1.35", replace(C0, kin=M.Kinetics(factors={1: 1.35, 3: 1.35})), ("limit", "crossing")),
    ("kPa in the CO2 term only", replace(C0, slip_units=(1.0, 1e-3)), ("slips",)),
    ("scan of readings scored without r6/r8", replace(C0, scan_keys=("r5/r2", "r6/r2", "r4/r9")), ("slips",)),
    ("runs computed with Table 3, not with the slips", replace(C0, slip_runs=False), ("slip_runs",)),
]
claims.define_rows([r[0] for r in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, DATA))
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s
print(f"{'injected defect or competing reading':<52} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<52} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'} (identities)")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items() if v > 0.5) + ")")

# %% [markdown]
# **What the page does not claim.** That the authors made either slip, or which numbers they used. That a correction was or was not
# published. That Table 3 is the true kinetics: its ethylene plus higher hydrocarbons come out too low at 830 °C, its conversions at
# 700 °C are too low at short and too high at long contact time, and its constants were fitted to these runs. That the page reproduces the authors' simulations in Fig. 9. Anything outside the ranges of Table 2, or on
# other catalysts: the authors propose the kinetics for similar ones after adjusting the parameters (pp. 2573 and 2577), which is not tested here. Or with much gas-phase volume, which the paper itself excludes (p. 2577). That the two losses of steps 3 and 6 can be ranked at 830 °C: their gains are nearly
# equal there.

# %% [markdown]
# ## What pymrm adds
#
# The ratios and the sign test of R3 need no solver. For the reactor, pymrm supplies the upwind and divergence operators, `NumJac` and `newton`
# for nine species in one solve without marching, and the checks `check_jacobian`, `observed_orders` and `find_roots`. What is worth copying is the treatment of a reactant
# that vanishes at a finite contact time: fractional orders made first order through zero, unknowns scaled to 100 mol fed, bounds at zero and monotone damping. The yields at
# exhaustion and the crossing come from the SciPy route, which suits an end point better. The paper prints a reactor model and its parity plots; the gains, the crossing and the
# comparison of table, ratios and runs are additions of this page.

# %% [markdown]
# ## Reuse
#
# - **Take the constants from Table 3**, not from the ratios on p. 2576. Use CO2 in the last term of Eq. 12, exponent 2 in Eq. 13, pressures in Pa and $k_{0,2}$ per Pa.
# - **Another feed or temperature:** `StanschPlugFlow(Kinetics(), T_C, feed, length).solve()` gives the profiles; `c2_exhaustion(kin, T_C, feed)` the yield at exhaustion. Stay within
#   Table 2 (700 to 955 °C, 10 to 95 kPa CH4, 1 to 20 kPa O2, contact time 0.76 to 250 kg s/m³) and feed more methane than oxygen: `c2_exhaustion` needs oxygen to run out first.
#   It does not check the contact time: the paragraph below this list says where feeds pass the limit, and `OxygenMarch(kin, T_C, feed).exhaust().x_ex` gives it. Ethane in the feed is counted in the yield.
# - **Another catalyst:** pass changed constants or factors to `Kinetics` and compare `c2_exhaustion` with each group halved; `crossing` gives the
#   temperature of the switch and raises when there is none.
# - **For ethylene** treat the set with care: it underpredicts the 830 °C runs. A slower step 6 fits them better if the other rates are kept, but those runs do not fix step 6.
# - **Related pages:** `C2.10` and `C2.11` (selective oxidation, where the product burns too), `C2.13` (oxidation kinetics in a plug flow), `C2.8` (many species in one plug flow), `D3.5` and `D3.8` (reactors
#   with selectivity problems).

# %%
_lim = 250.0                                   # longest contact time of Table 2, kg s/m3
_fd = lambda m, o: {"CH4": m, "O2": o, "N2": 1 - m - o}
_TL = [M.contact_limit_T(K0, _fd(m, o), limit=_lim) for m, o in ((0.2, 0.19), (0.1, 0.095), (0.4, 0.19), (0.7, 0.19))]
say("**Contact time.** `c2_exhaustion` does not check it. Table 2 reaches <<lim:.0f>> kg s/m³, and feeds with much oxygen pass that below about <<t0:.0f>> °C: "
    "20 % CH4 with 19 % O2 needs <<x0:.0f>> kg s/m³ at 750 °C and is within it only above <<t0:.0f>> °C; the temperatures are <<t1:.0f>> °C for 10 % CH4 with 9.5 % O2, "
    "<<t2:.0f>> °C for 40 % with 19 % and <<t3:.0f>> °C for 70 % with 19 %. A lean feed, 10 % CH4 with 1 % O2, needs <<xl:.0f>> kg s/m³ at 700 °C.",
    lim=_lim, t0=_TL[0], t1=_TL[1], t2=_TL[2], t3=_TL[3], x0=M.OxygenMarch(K0, 750.0, _fd(0.2, 0.19)).exhaust().x_ex,
    xl=M.OxygenMarch(K0, 700.0, _fd(0.1, 0.01)).exhaust().x_ex)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

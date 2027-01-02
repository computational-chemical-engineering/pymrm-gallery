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
# title: "Sundaram and Froment (1977): steam cracking, does the superposed mixture scheme follow from the single-feed fits?"
# description: "The printed constants from per-temperature estimates to Arrhenius lines to the superposed mixture schemes, and the mixture schemes in an isothermal plug flow against the printed yield curves."
# categories: [sec:C, struct:S2, tier:T1, data:tier2]
# date: 2026-11-29
# ---
#
# # Sundaram and Froment (1977): steam cracking kinetics from single feeds to mixtures
#
# **Catalog ID:** `C2.8` · **Structures:** `S2` · **Tier:** T1
#
# **The steam-cracking schemes that Sundaram and Froment (1977) print for mixtures follow from
# their single-feed fits, apart from a few adapted frequency factors.** For propylene to acetylene
# and methane the ethane fit gives 97 times the constant of the propane fit at 800 °C. In the mixtures
# the yields rule out the ethane constant: it gives a fifth of the propylene measured in a 50/50 feed at three
# quarters propane conversion. Row 12 in Table 6 of part II is very probably printed ten times too large:
# it gives a fifth of the ethylene that the authors calculated. The page integrates the schemes
# with pymrm in an isothermal tube.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.8-sundaram-froment-thermal-cracking"  # equals the page directory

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
import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from IPython.display import HTML, Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
from pymrm.checks import find_roots, observed_orders
from model import (R_KCAL, Feed, PlugFlow, Scheme, apparent_energy, arrhenius,
                   closed_form_irreversible, equilibrium_conversion, half_ulp, half_units,
                   implied_k775, kelvin, march, molar_mass, parse_reaction,
                   quadrature_reversible, se_deviation, two_point_line, vant_hoff_energy)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])


def show(df, uuid, fmt=None):
    """Display a table with a pinned id, so two runs print the same HTML."""
    display(HTML(df.style.hide(axis="index").format(fmt or {}).set_uuid(uuid).to_html()))


# %% [markdown]
# ## Background
#
# Steam cracking turns ethane, propane and butanes into ethylene and propylene in fired
# tubular coils at about 800 °C. The chemistry is a free-radical chain, but for reactor
# design Sundaram and Froment (Chem. Eng. Sci. 32, 601-608 and 609-617, 1977) reduce it
# to molecular reactions whose rate constants are estimated from pilot-plant yields.
# Their procedure has three links:
#
# 1. **Per feed and temperature**, multiresponse regression in an isothermal plug flow in
#    the "equivalent reactor volume" gives each rate constant with a $t$ value (part I
#    Tables 2 and 5, part II Table 2).
# 2. **Arrhenius lines** through those estimates give $A$ and $E$ (part I Tables 3 and 6,
#    part II Tables 3 and 5).
# 3. **Superposition:** a mixture scheme takes each reaction's constants from the feed in
#    which that reaction "is more important", because there its parameters "are most likely
#    determined with greater accuracy" (part II p. 615), and cites the source of every
#    row (part I Table 7, part II Table 6). Part II: "Only the frequency factors of (12),
#    (13) and (19) of Table 6 had to be slightly adapted to come to a better fit".
#
# The question of this page: does every constant of the superposed schemes follow, link by
# link, from the printed single-feed results, and what does the superposition have to
# choose where the single-feed schemes of one molecular reaction disagree? Two statements on
# the main ethane reaction are tested at a page condition: part I p. 602, "Reaction (3)
# accounts for more than 90% of the total reaction rate", and p. 603, "the main reaction
# accounts for roughly 90% of the total ethane conversion". The page reads part I's
# reaction (3), the reversible dehydrogenation, as reaction 1 of model III,
# C2H6 ⇌ C2H4 + H2.
#
# Not on this page: parity against single measured runs, which the papers do not tabulate
# (`C2.1` does that for steam reforming), the non-isothermal tube (`C2.10`), and the radical-to-molecular reduction
# (part I eqs 1 to 7), which is algebra with no printed radical constants.

# %% [markdown]
# ## The published model
#
# **Ethane model III** (part I Table 1), species C2H6, C2H4, H2, C3H8, CH4, C3H6, C2H2,
# C4H6, concentrations $C_j = (F_j/F_t)\,P_t/(R_g T)$ with steam in $F_t$:
#
# | no | reaction | rate (mol/(l s)) |
# |---|---|---|
# | 1 | C2H6 ⇌ C2H4 + H2 | $k_1\,[C_{C_2H_6} - C_{C_2H_4} C_{H_2}/K_{c1}]$ |
# | 2 | 2C2H6 → C3H8 + CH4 | $k_2\,C_{C_2H_6}$ (first order, part I p. 602) |
# | 5 | C3H6 ⇌ C2H2 + CH4 | $k_5\,[C_{C_3H_6} - C_{C_2H_2} C_{CH_4}/K_{c5}]$ |
# | 6 | C2H2 + C2H4 → C4H6 | $k_6\,C_{C_2H_2} C_{C_2H_4}$ |
# | 8 | C2H4 + C2H6 → C3H6 + CH4 | $k_8\,C_{C_2H_4} C_{C_2H_6}$ |
#
# **Propane model I** (part I Table 4) and the **ethane-propane scheme** (part I Table 7,
# ten reactions) use the same forms. The papers print rate equations only for ethane and
# iso-butane; for the others the order is read from the units of $A$: a constant without
# a dagger (1/s) is first order in the first reactant, also for 2C3H6 → 3C2H4; a dagger
# (l/(mol s)) is $k\,C_a C_b$; a reversible step subtracts the products over $K_c$.
#
# **Arrhenius law** $k = A\exp(-E/(RT))$, $T = t + 273.15$ K. **Plug flow** in the
# equivalent reactor volume (part I eq. 19), isothermal and isobaric:
#
# $$\frac{dF_j}{dV_e} = \sum_i \nu_{ij}\, r_i .$$
#
# **Page quantities.** The standard error of an estimate is $SE = k/t$ (the papers print
# $t$, not SE; degrees of freedom only for iso-butane, 102 and 103); a line's deviation at an estimate is
# $(k_{Arr} - k)/SE$, compared with the two-sided 95 % normal band $z = 1.96$. A two-point
# line through the 800 and 825 °C estimates has $E_2 = R\ln(k_{825}/k_{800})/(1/T_{800} -
# 1/T_{825})$. If a printed line is an unweighted least-squares fit in $\ln k$ through 775,
# 800 and 825 °C, its residuals sum to zero, which fixes the 775 °C estimate it was drawn
# through. The apparent activation energy of propane reactions 1 + 2 is $E_{app} = (k_1 E_1
# + k_2 E_2)/(k_1 + k_2)$. A printed constant is compared with a computed one in
# half-units of its last printed digit. The cumulative share of reaction 1 in the ethane
# conversion is $S_1 = \int r_1\,dV_e / (F_{1,0} - F_1)$; beside it the local shares
# $r_1/(r_1 + 2r_2 + r_8)$ (of the ethane consumption) and $r_1/\sum_i r_i$ (of all rates).
#
# | symbol | code |
# |---|---|
# | $k$, $A$, $E$, $t$ | `value`, `A`, `E`, `t` columns; `arrhenius` |
# | $SE$ deviation, $E_2$, implied $k_{775}$ | `se_deviation`, `two_point_line`, `implied_k775` |
# | $F_j$, $V_e$ | `PlugFlow` (pymrm), `march` (scipy) |
# | $S_1$ | extent of reaction 1 carried as one more field |

# %% [markdown]
# ## Parameters and assumptions
#
# - **Constants as printed:** every $A$, $E$, estimate, $t$ and $K_c$ from the CSVs
#   below; nothing is fitted.
# - **Gas constant** $R = 8.314462618/4184$ kcal/(mol K) (the papers do not state theirs).
#   DECISION: alternative 1.987, shown as a break row.
# - **Test condition (TC)** of the plug flows, a page choice, not a pilot run: 800 °C,
#   2.0 atm, 0.4 kg steam per kg hydrocarbon (inside the ethane runs' range, part I
#   p. 601), $K_c$ from the part I tables at 800 °C. Feed E: 100 mol/h ethane. Feed M:
#   1 kg/h of 50/50 wt % ethane/propane (one of the mixtures of part I p. 607). Feed B:
#   1 kg/h of 25/75 wt % n-butane/ethane (part II Fig. 5), $K_c$ from the forms of part II.
# - **Part II Table 6 row 12** (n-C4H10 → C3H6 + CH4) is printed with $A = 7.0\times10^{13}$;
#   the page integrates $7.0\times10^{12}$ and shows the printed value beside it (R6). DECISION.
#   Row 4 takes the value of footnote (a), as the table prescribes for n-butane with ethane.
#   Rows 17, 22 and 23 (1-C4H8, 2-C4H8 and C3H4 → C6+) do not balance as printed and are kept
#   so: each is one mole for one mole into a species that is in no rate, so the other
#   yields stay practically unchanged.
# - **Part I Table 7 row 4** is printed "C3H6 → 3C2H4", which does not balance carbon;
#   part I Table 4 and part II Table 6 row 9 print 2C3H6 → 3C2H4, used here. DECISION;
#   as printed is a break row.
# - **Share reading:** the cumulative $S_1$ matches the p. 603 wording ("of the total
#   ethane conversion"); the local readings are printed beside it. DECISION.
# - **Isothermal, isobaric plug flow in $V_e$** at a stated $T$ and $P$: the papers'
#   reduced problem. The page's $V_e$ values are for the page feeds, not the pilot
#   reactor's volumes; conversion is the page's coordinate. C6 carries no hydrogen
#   (part I p. 605).

# %%
TC = {"t_c": 800.0, "P": 2.0, "dilution": 0.4}   # degC, atm, kg steam/kg hydrocarbon (page choice)
FEED_E = {"C2H6": 100.0 / 3600.0 * molar_mass("C2H6")}     # g/s: 100 mol/h ethane
FEED_M = {"C2H6": 500.0 / 3600.0, "C3H8": 500.0 / 3600.0}  # g/s: 1 kg/h, 50/50 wt %
FEED_B = {"n-C4H10": 250.0 / 3600.0, "C2H6": 750.0 / 3600.0}  # g/s: 1 kg/h, 25/75 wt % (part II Fig. 5)
FEED_IB = {"n-C4H10": 500.0 / 3600.0, "i-C4H10": 500.0 / 3600.0}  # g/s: 1 kg/h, 50/50 wt % (part II Fig. 4)
FEED_T = {"C2H6": 415.0 / 3600.0, "C3H8": 375.0 / 3600.0, "n-C4H10": 210.0 / 3600.0}  # 41.5/37.5/21 wt % (II Fig. 6)
FIG_CORNERS = list(itertools.product((750.0, 850.0), (1.5, 2.3)))   # degC, atm: spread of the R6 yields
X_B = 61.3                    # n-butane conversion (%) of the pymrm comparison with part II Fig. 5
ROW12_USED = 7.0e12           # part II Table 6 row 12 as integrated here (printed 7.0e13, see R6)
# iso-butane lines through two estimates only: "The activation energies for the other reactions
# [than k1, k2, k3, k14 of Fig. 1] were based upon the results at 775 and 800 C only" (part II p. 611)
TEXT_TWO_POINT = {("ibu", "k8"), ("ibu", "k12"), ("ibu", "k15")}
X_E, X_P = 0.6, 0.75          # ethane conversion (R4) and propane conversion (R5) of the statements
SHARE_LEVEL = 0.90            # "more than 90%" (part I p. 602)
LADDER = (500, 1000, 2000, 4000)            # cells; Richardson over h, h^2, h^3
ORDER_NS = (250, 500, 1000, 2000, 4000, 8000)
CORNERS = list(itertools.product((775.0, 800.0, 825.0), (1.5, 2.0), (0.4, 1.0)))
Z95 = float(stats.norm.ppf(0.975))
TWO_POINT_TOL = 2.0             # half-units of E: a pair this close to its two-point line is on it
DEFAULTS = dict(R=R_KCAL, t_shift=0.0, k8_A=None, se_factor=1.0, z=Z95, eapp="weighted",
                f_dof=True, alpha=0.95, compare=("A", "E", "reaction"), mantissa_only=False,
                row4_printed=False, reverse1=True, share="cumulative", extrapolate=True,
                expansion=True, order_pairs=False, A_slip=0, eth_r2_one=False, order_ns=ORDER_NS, kc_check_t=800.0,
                t_shift_polyfit=0.0, R_cd=None, E_shift_implied=0.0, radau_rtol2=1e-10,
                z_one=1.645, sweep_cap=False, ibu_two_point=True, footnote_a=True, fig5_axis=1.0,
                fig4_axis=1.0, fig2_axis=1.0, figII_axis=1.0)

# %% [markdown]
# ## The data
#
# Five tables and one set of figure readings. The tables are transcribed from the page images (the scans' text layer drops subscripts
# and prints the decimal point as a gap), each with a `.meta.yaml` provenance sidecar,
# loaded as strings so the printed digits are kept. The figure readings are points of
# part I Fig. 2 (ethane estimates at 775 °C), part I Fig. 4 (propylene) and part II Fig. 5
# (ethylene and propylene), and one ethylene point each of part II Figs 4 and 6, with their reading
# errors. Part II Figs 1 and 3 are not read, so the n-butane estimates, printed only as points in part II Fig. 3, are not tested.

# %%
NAMES = ["sundaram-1977-estimates.csv", "sundaram-1977-arrhenius.csv",
         "sundaram-1977-mixture-schemes.csv", "sundaram-1977-equilibrium.csv",
         "sundaram-1977-stated.csv", "sundaram-1977-figure-readings.csv"]
est, arr, mix, eqc, stated, figs_read = (load_data(n, page=PAGE, dtype=str) for n in NAMES)
stated = stated.set_index("quantity")
for n in NAMES:
    print(cite_data(load_meta(n, page=PAGE)))
LINES = {(r.part + r.table, r.coefficient): r for r in arr.itertuples()}
show(arr[["part", "table", "coefficient", "reaction", "A", "E", "dagger", "source"]].fillna(""), "c28arr")


def Kc_at(t_c):
    """``{reaction: K_c}`` from the part I tables at a tabulated temperature."""
    sub = eqc[(eqc.kind == "table") & (eqc.T_C.astype(float) == float(t_c))]
    return {r.reaction: float(r.Kc) for r in sub.itertuples()}


# %% [markdown]
# ## PyMRM implementation
#
# Results R1 to R3 are arithmetic on the printed tables (`tables` below). The plug flows
# of R4 to R6 are pymrm models (`PlugFlow` in `model.py`): the balances on a unit
# coordinate $\xi$ with $V_e = L\xi$, first-order upwind convection (inlet: Dirichlet,
# outward normal $-\xi$, $u = u_{in}$; outlet: `{"outflow": True}`, read with
# `compute_boundary_values`), unknowns the flows over the total feed (order one), plus
# the extent of reaction 1, layout `(n, n_species + 1)`, a `NumJac` block per cell, one
# `pymrm.newton` solve per $L$. The volume at a conversion is a root in $L$ by
# `pymrm.checks.find_roots` on each grid of a ladder (500 to 4000 cells), and every
# quantity at that conversion is extrapolated over $h$, $h^2$ and $h^3$ on its own ladder.
# `march` integrates the same balances with scipy Radau as an independent route.

# %%
def line_AE(key, coef, d):
    """Printed ``(A, E)`` of a line, with the k8 exponent defect where asked."""
    r = LINES[(key, coef)]
    A = float(r.A)
    if key == "I3" and coef == "k8" and d["k8_A"] is not None:
        A = d["k8_A"]
    return A, float(r.E)


def norm_reaction(text):
    """A reaction as sets of (coefficient, species), names without 1- and the C6 '+'."""
    reac, prod, rev = parse_reaction(text)
    clean = lambda side: frozenset((c, s.removeprefix("1-").rstrip("+")) for c, s in side)  # noqa: E731
    return clean(reac), clean(prod), rev


# cited single-feed entry of every superposed row: (table key, coefficient)
CITED = {("I", n): ("I6", f"k{n}") for n in range(1, 8)}
CITED.update({("I", 8): ("I3", "k1"), ("I", 9): ("I3", "k6"), ("I", 10): ("I3", "k8")})
CITED.update({("II", n): v for n, v in enumerate(
    [("I3", "k1"), ("I6", "k6"), ("I3", "k6"), ("I3", "k2"), ("I3", "k8"), ("I6", "k2"),
     ("I6", "k1"), ("I6", "k3"), ("I6", "k4"), ("I6", "k5"), ("I6", "k7"), ("II5", "k1"),
     ("II5", "k3"), ("II5", "k12"), ("II5", "k13"), ("II3", "k8"), ("II5", "k11"),
     ("II3", "k1"), ("II3", "k2"), ("II3", "k3"), ("II3", "k14"), ("II3", "k12"),
     ("II3", "k15")], start=1)})
PAIRS = [("eth", "I", "2", "III", "I3"), ("pro", "I", "5", "I", "I6"),
         ("ibu", "II", "2", "II", "II3")]


def mixture_reactions(d):
    rows = mix[mix.part == "I"]
    rx = list(rows.reaction)
    if not d["row4_printed"]:
        rx[3] = "2C3H6 -> 3C2H4"      # part I Table 4 and part II Table 6 row 9 (M2)
    return rows, rx


def tables(**defects):
    """R1 to R3 and the table checks of V1 and V5 (arithmetic on the printed tables)."""
    d = {**DEFAULTS, **defects}
    R, ts, z = d["R"], d["t_shift"], d["z"]
    out, pairs = {}, []
    # R1: every printed line at every printed estimate, in SE = k/t
    for label, part, table, model, key in PAIRS:
        sub = est[(est.part == part) & (est.table == table) & (est.model == model)]
        for r in sub.itertuples():
            A, E = line_AE(key, r.coefficient, d)
            dev = se_deviation(A, E, float(r.T_C) + ts, r.value, float(r.t) / d["se_factor"], R)
            out[f"R1_{label}_{r.coefficient}_{r.T_C}_dev_SE"] = dev
            pairs.append((label, r.coefficient, r.T_C, r.value, r.t, dev))
    out["_pairs"] = pd.DataFrame(pairs, columns=["feed", "k", "T_C", "estimate", "t", "dev_SE"])
    out["R1_n_comparisons"] = len(pairs)
    out["_abs_dev"] = np.abs(out["_pairs"].dev_SE.to_numpy())
    out["R1_n_within_z95"] = int(np.sum(out["_abs_dev"] < z))
    # two-point lines through the 800 and 825 degC ethane estimates
    e3 = est[(est.part == "I") & (est.table == "2") & (est.model == "III")].set_index(["coefficient", "T_C"])
    pf_gap = 0.0
    for c in ("k1", "k2", "k5", "k6", "k8"):
        k800, k825 = float(e3.loc[(c, "800"), "value"]), float(e3.loc[(c, "825"), "value"])
        E2, A2 = two_point_line(k800, 800.0 + ts, k825, 825.0 + ts, R)
        out[f"R1_eth_{c}_E2pt_kcal"], out[f"R1_eth_{c}_A2pt"] = E2, A2
        A_print = d["k8_A"] if (c == "k8" and d["k8_A"] is not None) else LINES[("I3", c)].A
        out[f"R1_eth_{c}_E2pt_halfunits"] = half_units(E2, LINES[("I3", c)].E)
        out[f"R1_eth_{c}_A2pt_halfunits"] = half_units(A2, f"{float(A_print):.3e}")
        tp = kelvin(np.array([800.0, 825.0]) + d["t_shift_polyfit"])
        slope = np.polyfit(1.0 / tp, np.log([k800, k825]), 1)[0]
        pf_gap = max(pf_gap, abs(-R * slope - E2))
        if c in ("k1", "k8"):
            A, E = line_AE("I3", c, d)
            t3 = np.array([775.0, 800.0, 825.0]) + ts
            k775 = implied_k775(A, E + d["E_shift_implied"], k800, k825, R, t3)
            out[f"R1_eth_{c}_implied_k775"] = k775
            out[f"R1_eth_{c}_implied_k775_over_line"] = k775 / arrhenius(A, E, 775.0 + ts, R)
            out[f"R1_eth_{c}_implied_k775_rel_per_halfunit_E"] = (
                implied_k775(A, E + half_ulp(LINES[("I3", c)].E), k800, k825, R, t3) / k775 - 1.0)
            resid = np.log([arrhenius(A, E, t, R) for t in t3]) - np.log([k775, k800, k825])
            out[f"V5_{c}_implied_residual_sum"] = abs(resid.sum())
    out["V5_two_point_vs_polyfit_kcal"] = pf_gap
    # pairs on a line through exactly their own two estimates pass by construction
    tp_k = [c for c in ("k1", "k2", "k5", "k6", "k8") if abs(out[f"R1_eth_{c}_E2pt_halfunits"]) <= TWO_POINT_TOL]
    pr = out["_pairs"]
    on_tp = ((pr.feed == "eth") & pr.k.isin(tp_k) & pr["T_C"].isin(["800", "825"])).to_numpy()
    if d["ibu_two_point"]:      # part II p. 611: these three iso-butane lines rest on 775 and 800 degC only
        on_tp = on_tp | np.array([(f, k) in TEXT_TWO_POINT for f, k in zip(pr.feed, pr.k)])
    out["R1_n_two_point_pairs"] = int(on_tp.sum())
    out["_abs_dev_testable"] = out["_abs_dev"][~on_tp]
    out["R1_n_testable"] = len(out["_abs_dev_testable"])
    out["R1_n_within_z95_testable"] = int(np.sum(out["_abs_dev_testable"] < z))
    out["R1_expected_misses"] = out["R1_n_testable"] * 2.0 * float(stats.norm.sf(z))
    for c in ("k1", "k8"):      # part I Fig. 2: the ethane estimates plotted at 775 degC, per hour
        r = figs_read[(figs_read.figure == "2") & (figs_read.quantity == c)].iloc[0]
        out[f"R1_fig2_eth_{c}_775"] = float(r.value) * d["fig2_axis"] / 3600.0
    out["R1_two_point_max_abs_halfunits_k2_k5_k6"] = max(
        abs(out[f"R1_eth_{c}_E2pt_halfunits"]) for c in ("k2", "k5", "k6"))
    # R2: E_app of propane k1 + k2
    t5 = est[(est.part == "I") & (est.table == "5") & (est.model == "I")].set_index("coefficient")
    E12 = [line_AE("I6", c, d)[1] for c in ("k1", "k2")]
    eapp = (apparent_energy if d["eapp"] == "weighted" else lambda k, E: float(np.mean(E)))
    out["R2_pro_Eapp_T5weights_kcal"] = eapp([float(t5.loc[c, "value"]) for c in ("k1", "k2")], E12)
    for t in (775, 800, 825):
        ks = [arrhenius(*line_AE("I6", c, d), t + ts, R) for c in ("k1", "k2")]
        out[f"R2_pro_Eapp_T6_{t}_kcal"] = eapp(ks, E12)
    out["R2_pro_Eapp_T_span_kcal"] = out["R2_pro_Eapp_T6_825_kcal"] - out["R2_pro_Eapp_T6_775_kcal"]
    out["R2_pro_Eapp_halfunits"] = half_units(out["R2_pro_Eapp_T5weights_kcal"],
                                              stated.loc["E_app_propane_k1_k2", "value"])
    R_cd, h = (d["R_cd"] or R), 1e-6
    lnk = lambda x: np.log(sum(A * np.exp(-E * x / R) for A, E in  # noqa: E731
                               (line_AE("I6", c, d) for c in ("k1", "k2"))))
    x800 = 1.0 / kelvin(800.0 + ts)
    out["V5_Eapp_vs_central_difference_kcal"] = abs(
        -R_cd * (lnk(x800 + h) - lnk(x800 - h)) / (2 * h) - out["R2_pro_Eapp_T6_800_kcal"])
    # R2: F test of part II p. 611
    s1, n1, s2, n2 = (float(stated.loc[q, "value"]) for q in
                      ("SSQ_model_I", "dof_model_I", "SSQ_model_II", "dof_model_II"))
    out["R2_ibu_F"] = (s1 / n1) / (s2 / n2) if d["f_dof"] else s1 / s2
    out["R2_ibu_Fcrit95_102_103"] = float(stats.f.ppf(d["alpha"], n1, n2))
    out["R2_ibu_Fcrit95_120_120"] = float(stats.f.ppf(d["alpha"], 120, 120))
    out["R2_ibu_Fcrit_halfunits_vs_print"] = half_units(out["R2_ibu_Fcrit95_102_103"],
                                                        stated.loc["F_crit_tabulated", "value"])
    out["R2_ibu_F_halfunits_vs_print"] = half_units(out["R2_ibu_F"], stated.loc["F_ibutane_775", "value"])
    out["R2_z95_two_sided"] = z
    # R2: ethane model II rejection; t statements
    e2 = est[(est.part == "I") & (est.table == "2") & (est.model == "II")].set_index(["coefficient", "T_C"])
    k800, k825 = float(e2.loc[("k6", "800"), "value"]), float(e2.loc[("k6", "825"), "value"])
    out["R2_eth_m2_k6_E2pt_kcal"] = two_point_line(k800, 800.0 + ts, k825, 825.0 + ts, R)[0]
    out["R2_eth_m2_k6_diff_SE800"] = (k825 - k800) / (k800 / float(e2.loc[("k6", "800"), "t"]) * d["se_factor"])
    t_eth = np.abs(e3.t.astype(float).to_numpy()) / d["se_factor"]
    t_pro = np.abs(t5.t.astype(float).to_numpy()) / d["se_factor"]
    out["_t_eth"], out["_t_pro"] = t_eth, t_pro
    out["R2_eth_m3_n_t_beyond_z"] = int(np.sum(t_eth > z))
    out["R2_pro_m1_n_t_beyond_z"] = int(np.sum(t_pro > z))
    out["R2_pro_m1_n_t"] = len(t_pro)
    out["R2_pro_m1_n_t_beyond_one_sided"] = int(np.sum(t_pro > d["z_one"]))
    out["R2_z95_one_sided"] = d["z_one"]
    out["R2_ibu_dof_model_I"], out["R2_ibu_dof_model_II"] = n1, n2
    p2 = est[(est.part == "I") & (est.table == "5") & (est.model == "II")].set_index("coefficient")
    t11 = p2.loc["k11", "t"]
    out["R2_pro_m2_k11_t_minus_z_halfunits"] = (abs(float(t11)) / d["se_factor"] - z) / half_ulp(t11)
    # R2: K_c, part II forms against part I tables; van 't Hoff
    form = {r.reaction: r for r in eqc[eqc.kind == "form"].itertuples()}
    excess = []
    for lab, rx in (("Kc1", "C2H6 = C2H4 + H2"), ("Kc5", "C3H6 = C2H2 + CH4")):
        f = form[rx]
        for t in (775, 800, 825):
            T = kelvin(t + ts)
            ratio = float(f.K0) * np.exp(-float(f.dU) / (R * T)) / Kc_at(t)[rx]
            # the largest relative move half a printed unit of K0 and of dU can cause
            band = (1 + half_ulp(f.K0) / float(f.K0)) * np.exp(half_ulp(f.dU) / (R * T)) - 1
            out[f"R2_{lab}_partII_over_partI_{t}"] = ratio
            out[f"R2_{lab}_partII_band_{t}"] = band
            excess.append(abs(ratio - 1.0) / band)
    out["_Kc_excess"] = np.array(excess)
    out["R2_Kc_n_outside_band"] = int(np.sum(out["_Kc_excess"] > 1.0))
    for lab in ("Kc1", "Kc5", "Kc2"):
        sub = eqc[(eqc.kind == "table") & (eqc.label == lab)]
        out[f"R2_{lab}_vantHoff_dU_kcal"] = vant_hoff_energy(sub.T_C.astype(float) + ts, sub.Kc, R)
    # R3: shared reactions, adaptation factors, row-by-row bookkeeping
    T800 = 800.0 + ts
    out["R3_C3H6_C2H2_ethane_over_propane_k_800"] = (
        arrhenius(*line_AE("I3", "k5", d), T800, R) / arrhenius(*line_AE("I6", "k6", d), T800, R))
    mant = (lambda a: float(f"{a:.3e}".split("e")[0])) if d["mantissa_only"] else float
    A_mix = lambda r: float(r.A) + 2 * d["A_slip"] * half_ulp(r.A)  # noqa: E731
    t6 = mix[mix.part == "II"].set_index("no")
    for row, name in ((4, "R3_factor_2C2H6_row4_Estar"), (11, "R3_factor_butene_row11_Pstar"),
                      (12, "R3_factor_row12_Bstar"), (13, "R3_factor_row13_Bstar"),
                      (19, "R3_factor_row19_iBstar")):
        key, coef = CITED[("II", row)]
        out[name] = mant(A_mix(t6.loc[str(row)])) / mant(line_AE(key, coef, d)[0])
    e3k5 = est[(est.part == "I") & (est.table == "2") & (est.model == "III") & (est.coefficient == "k5")]
    for T in (800, 825):
        row = e3k5[e3k5.T_C == str(T)].iloc[0]
        k_pro_T = arrhenius(*line_AE("I6", "k6", d), T + ts, R)
        out[f"R3_C3H6_pro_below_eth_SE_{T}"] = (float(row.value) - k_pro_T) / (
            float(row.value) / (float(row.t) / d["se_factor"]))
    out["R3_factor_row12_used"] = (ROW12_USED + d["A_slip"] * 1e11) / line_AE("II5", "k1", d)[0]
    out["R3_k_C3H6_eth_800"] = arrhenius(*line_AE("I3", "k5", d), T800, R)
    out["R3_k_C3H6_pro_800"] = arrhenius(*line_AE("I6", "k6", d), T800, R)
    t7 = mix[mix.part == "I"].set_index("no")
    out["R3_factor_T7_row7_Pstar"] = mant(A_mix(t7.loc["7"])) / mant(line_AE("I6", "k7", d)[0])
    for name, (k_a, c_a), (k_b, c_b) in (
            ("R3_k_factor_800_E65p21_vs_65p20", ("II3", "k10"), ("I3", "k1")),
            ("R3_k_factor_800_E35p50_vs_35p00", ("II5", "k7"), ("II3", "k8"))):
        dE = float(LINES[(k_a, c_a)].E) - float(LINES[(k_b, c_b)].E)
        out[name] = float(np.exp(-dE / (R * kelvin(T800))))
    book = []
    for part in ("I", "II"):
        rows = mix[mix.part == part]
        rx = mixture_reactions(d)[1] if part == "I" else list(rows.reaction)
        for r, reaction in zip(rows.itertuples(), rx):
            key, coef = CITED[(part, int(r.no))]
            A_s, E_s = line_AE(key, coef, d)
            same = {"A": mant(A_mix(r)) == mant(A_s), "E": float(r.E) == E_s,
                    "reaction": norm_reaction(reaction) == norm_reaction(LINES[(key, coef)].reaction)}
            if all(same[c] for c in d["compare"]):
                verdict = "identical"
            else:
                verdict = next(f"{c} differs" for c in ("reaction", "A", "E")
                               if c in d["compare"] and not same[c])
            book.append((part, int(r.no), reaction, r.A, r.E, r.source, key + " " + coef,
                         f"{A_s:.4g}", f"{E_s:.2f}", verdict))
    book = pd.DataFrame(book, columns=["part", "row", "reaction", "A", "E", "source", "cited",
                                       "A cited", "E cited", "verdict"])
    out["_book"] = book
    for part, tab in (("I", "T7"), ("II", "T6")):
        b = book[book.part == part]
        out[f"R3_part{part}_{tab}_rows"] = len(b)
        out[f"R3_part{part}_{tab}_identical"] = int((b.verdict == "identical").sum())
    b2 = book[book.part == "II"]
    out["R3_partII_T6_A_differs"] = int((b2.verdict == "A differs").sum())
    out["R3_partII_T6_E_differs"] = int((b2.verdict == "E differs").sum())
    union = {norm_reaction(r.reaction) for r in arr[arr.table.isin(["3", "6"]) & (arr.part == "I")].itertuples()}
    out["R3_union_ethane_propane_reactions"] = len(union)
    out["R3_T7_reactions_in_union"] = sum(norm_reaction(x) in union for x in mixture_reactions(d)[1])
    # V1: element balance of every reaction of ethane model III and part I Table 7
    imb = np.vstack([ethane_scheme(d).element_imbalance(), mixture_scheme(d).element_imbalance()])
    out["V1_n_reactions_unbalanced"] = int(np.sum(np.abs(imb).max(axis=1) > 0))
    return out


def ethane_scheme(d, t_c=TC["t_c"], only_r1=False):
    rows = arr[(arr.part == "I") & (arr.table == "3")]
    if only_r1:
        rows = rows[rows.coefficient == "k1"]
    AE = [line_AE("I3", c, d) for c in rows.coefficient]
    rev = [d["reverse1"] if c == "k1" else True for c in rows.coefficient]
    rx = ["C2H6 -> C3H8 + CH4" if (d["eth_r2_one"] and c == "k2") else x
          for c, x in zip(rows.coefficient, rows.reaction)]
    return Scheme(rx, [a for a, _ in AE], [e for _, e in AE], rows.dagger == "1",
                  Kc_at(t_c), reverse=rev, R=d["R"])


def mixture_scheme(d, t_c=TC["t_c"], row6=None, row7=None):
    rows, rx = mixture_reactions(d)
    A, E = rows.A.astype(float).to_numpy().copy(), rows.E.astype(float).to_numpy().copy()
    if row6 == "E":    # C3H6 = C2H2 + CH4 from the ethane fit instead of the propane scheme's trial-and-error value
        A[5], E[5] = line_AE("I3", "k5", d)
    if row7 == "P":    # C3H6 + C2H6 -> C4H8 + CH4 with the unadapted propane A
        A[6], E[6] = line_AE("I6", "k7", d)
    return Scheme(rx, A, E, rows.dagger == "1", Kc_at(t_c), R=d["R"])


def Kc_forms(t_c, R=R_KCAL):
    """``{reaction: K_c}`` at any temperature: the forms of part II Tables 1 and 4, and for propane
    dehydrogenation a van 't Hoff line through the three values of part I p. 605."""
    T = kelvin(t_c)
    out = {r.reaction: float(r.K0) * float(np.exp(-float(r.dU) / (R * T)))
           for r in eqc[eqc.kind == "form"].itertuples()}
    sub = eqc[eqc.label == "Kc2"]
    line = np.polyfit(1.0 / kelvin(sub.T_C.astype(float)), np.log(sub.Kc.astype(float)), 1)
    out[sub.reaction.iloc[0]] = float(np.exp(np.polyval(line, 1.0 / T)))
    return out


def table6_scheme(d, column, t_c, row12=ROW12_USED, row2="P"):
    """Part II Table 6 for one mixture column (``nB_E``: n-butane with ethane).

    ``row12`` is the frequency factor of n-C4H10 -> C3H6 + CH4 (the printed 7.0e13 is very
    probably a misprint, R6); ``row2="E"`` takes C3H6 = C2H2 + CH4 from the ethane fit."""
    rows = mix[(mix.part == "II") & mix[column].str.startswith("x", na=False)]
    A, E = rows.A.astype(float).to_numpy().copy(), rows.E.astype(float).to_numpy().copy()
    no = rows.no.to_numpy()
    A[no == "12"] = row12
    if d["footnote_a"]:
        A[(no == "4") & (rows[column] == "x(a)").to_numpy()] = float(stated.loc["T6_footnote_a_A", "value"])
    A[(no == "11") & (rows[column] == "x(b)").to_numpy()] = float(stated.loc["T6_footnote_b_A", "value"])
    if row2 == "E":
        A[no == "2"], E[no == "2"] = line_AE("I3", "k5", d)
    return Scheme(rows.reaction, A, E, rows.dagger == "1", Kc_forms(t_c, d["R"]), R=d["R"])


def richardson(q):
    """Extrapolate rows of ``q`` (grids refined by 2) over h, h^2, h^3."""
    q = list(np.asarray(q, dtype=float))
    for p in range(1, len(q)):
        q = [(2 ** p * q[i + 1] - q[i]) / (2 ** p - 1) for i in range(len(q) - 1)]
    return q[0]


def at_conversion(feed, species, X, qfun, d, window=(0.02, 20.0)):
    """Quantities at an outlet conversion: on every grid of LADDER the volume L where the
    outlet conversion equals X (``find_roots``), then ``qfun`` there; extrapolated."""
    rows, pf, prev = [], None, None
    for i, n in enumerate(LADDER):
        pf = PlugFlow(feed, n=n)
        if prev is not None:
            pf.u = np.repeat(prev.u, 2, axis=0)     # warm start from the coarser grid
        f = lambda L: feed.conversion(pf.solve(L).outlet()[0], species) - X  # noqa: E731
        lo, hi, scan, log = ((*window, 16, True) if i == 0 else
                             (0.99 * rows[-1][0], 1.01 * rows[-1][0], 3, False))
        res = find_roots(f, lo, hi, n_scan=scan, log=log)
        if len(res["roots"]) != 1:
            raise RuntimeError(f"{len(res['roots'])} roots for X = {X} on {n} cells: {res['message']}")
        L = res["roots"][0]
        pf.solve(L)
        F, ext = pf.outlet()
        rows.append(np.array([L, *qfun(feed, F, ext, L)]))
        prev = pf
    rows = np.array(rows)
    return (richardson(rows) if d["extrapolate"] else rows[-1]), rows, pf


def balance_gap(feed, pf):
    """Largest relative C and H imbalance over all cells of a solve."""
    sch = feed.scheme
    F = pf.u[:, :len(sch.species)] * feed.Ft0
    ref = sch.atoms @ feed.F0
    return np.abs((F @ sch.atoms.T - ref) / ref).max(axis=0)


ETH_SP = ["C2H4", "H2", "CH4", "C3H6", "C3H8", "C2H2", "C4H6"]
MIX_SP = ["C2H4", "CH4", "C3H6", "H2", "C2H6", "C6", "C2H2", "C4H8", "C4H6"]


def ethane_q(feed, F, ext, L, share="cumulative"):
    """S1, local shares, Q1/Kc1 and wt % yields at an outlet state of feed E."""
    sch = feed.scheme
    r = feed.rates(F)
    j1 = sch.index("C2H6")
    cons = np.clip(-sch.nu[:, j1], 0.0, None) * r
    local = cons[0] / cons.sum()
    S1 = ext / (feed.F0[j1] - F[j1]) if share == "cumulative" else local
    C = feed.concentrations(F)
    Q1 = C[sch.index("C2H4")] * C[sch.index("H2")] / C[j1] / Kc_at(TC["t_c"])["C2H6 = C2H4 + H2"]
    return [S1, local, r[0] / r.sum(), Q1, *(feed.wt_pct(F, s) for s in ETH_SP)]


def mixture_q(feed, F, ext, L):
    sch = feed.scheme
    C_gap = (sch.atoms[0] @ F - sch.atoms[0] @ feed.F0) / (sch.atoms[0] @ feed.F0)
    return [feed.conversion(F, "C2H6"), *(feed.wt_pct(F, s) for s in MIX_SP), C_gap]


def reactor(parts, **defects):
    """R4, R5 and the plug-flow validations V1 to V4 for the parts asked."""
    d = {**DEFAULTS, **defects}
    t, P, dil = TC["t_c"] + d["t_shift"], TC["P"], TC["dilution"]
    out = {}
    if "eth" in parts:
        feed = Feed(ethane_scheme(d), FEED_E, dil, t, P)
        q, rows, pf = at_conversion(feed, "C2H6", X_E,
                                    lambda *a: ethane_q(*a, share=d["share"]), d)
        names = ["TC_eth_Ve_X0p6_l", "TC_eth_share_r1_X0p6", "TC_eth_local_ethane_share_r1_X0p6",
                 "TC_eth_local_r1_fraction_X0p6", "TC_eth_Q1_over_Kc1_X0p6",
                 *(f"TC_eth_wt_pct_{s}_X0p6" for s in ETH_SP)]
        out.update(zip(names, q))
        out["R4_S1_minus_level"] = out["TC_eth_share_r1_X0p6"] - SHARE_LEVEL
        out["_eth_rows"], out["_eth_pf"], out["_eth_feed"] = rows, pf, feed
        out["V1_eth_balance_max_rel"] = float(balance_gap(feed, pf).max())
        # where the share of reaction 1 in all rates falls through 0.90 (Radau route)
        sol = march(feed, out["TC_eth_Ve_X0p6_l"], rtol=1e-11, dense=True)
        at = lambda V: sol.sol(V)[:-1] * feed.Ft0  # noqa: E731
        res = find_roots(lambda V: ethane_q(feed, at(V), 0.0, V, share="local")[2] - SHARE_LEVEL,
                         1e-4, out["TC_eth_Ve_X0p6_l"], n_scan=40, log=True)
        # no crossing up to X = 0.6 (as without the reverse step): nan, which the break table skips
        out["R4_X_all_rates_share_level"] = (float(feed.conversion(at(res["roots"][0]), "C2H6"))
                                             if len(res["roots"]) == 1 else np.nan)
        xs = []
        for n in LADDER:
            pf1 = PlugFlow(feed, n=n).solve(1.0)
            xs.append(feed.conversion(pf1.outlet()[0], "C2H6"))
        out["TC_eth_X_at_Ve_1l"] = richardson(xs) if d["extrapolate"] else xs[-1]
    if "mix" in parts:
        cases = {"": {}, "row6E_": {"row6": "E"}, "row7P_": {"row7": "P"}}
        for tag, kw in cases.items():
            feed = Feed(mixture_scheme(d, **kw), FEED_M, dil, t, P)
            q, rows, pf = at_conversion(feed, "C3H8", X_P, mixture_q, d)
            vals = dict(zip(["Ve", "X_ethane", *MIX_SP, "C_gap"], q))
            if tag == "":
                out["TC_mix_Ve_Xp0p75_l"] = vals["Ve"]
                out["TC_mix_X_ethane_at_Xp0p75"] = vals["X_ethane"]
                out.update({f"TC_mix_wt_pct_{s}_Xp0p75": vals[s] for s in MIX_SP})
                out["TC_mix_C_excess_frac"] = vals["C_gap"]
                out["V1_mix_balance_max_rel"] = float(balance_gap(feed, pf).max())
                out["_mix_feed"], out["_mix_pf"] = feed, pf
            elif tag == "row6E_":
                out.update({f"TC_mix_row6E_wt_pct_{s}_Xp0p75": vals[s] for s in ("C3H6", "C2H2", "C4H6")})
            else:
                out["TC_mix_row7P_wt_pct_C4H8_Xp0p75"] = vals["C4H8"]
        out["R5_row6E_C3H6_drop_wt_pct"] = (out["TC_mix_wt_pct_C3H6_Xp0p75"]
                                            - out["TC_mix_row6E_wt_pct_C3H6_Xp0p75"])
    if "corners" in parts:
        out.update(corners(d))
    if "figs" in parts:
        out.update(figures(d, full="corners" in parts))
    if "v2" in parts:
        out.update(v2(d))
    if "v3" in parts:
        out.update(v3(d))
    if "radau" in parts:
        out.update(radau_check(d, out))
    return out


def corners(d):
    """S1 along the conversion up to 0.95 X_eq at the 12 corners, by the Radau route."""
    rows = []
    for t, P, dil in CORNERS:
        sch = ethane_scheme(d, t_c=t)
        feed = Feed(sch, FEED_E, dil, t + d["t_shift"], P)
        x_eq = equilibrium_conversion(feed, Kc_at(t)["C2H6 = C2H4 + H2"])
        sol = march(feed, 60.0, rtol=1e-10, dense=True)
        state = lambda V: sol.sol(V) * feed.Ft0  # noqa: E731
        X = lambda V: 1.0 - state(V)[0] / feed.F0[0]  # noqa: E731

        def share(V):
            u = state(V)
            return float(ethane_q(feed, u[:-1], u[-1], V, share=d["share"])[0])

        ends = []
        for target in (0.01, 0.95 * x_eq):
            res = find_roots(lambda V: X(V) - target, 1e-5, 60.0, n_scan=40, log=True)
            if len(res["roots"]) != 1:
                raise RuntimeError(f"corner {t, P, dil}: {res['message']}")
            ends.append(res["roots"][0])
        cross = find_roots(lambda V: share(V) - SHARE_LEVEL, *ends, n_scan=64, log=True)
        # the same level without the cap at 0.95 X_eq: along the whole march to 60 l
        full = find_roots(lambda V: share(V) - SHARE_LEVEL, ends[0], ends[1] if d["sweep_cap"] else 60.0,
                          n_scan=64, log=True)
        x_cross = X(full["roots"][0]) if len(full["roots"]) == 1 else np.nan
        rows.append((t, P, dil, x_eq, share(ends[1]), len(cross["roots"]), len(full["roots"]), x_cross))
    tab = pd.DataFrame(rows, columns=["T_C", "P_atm", "dilution", "X_eq", "S1_at_0.95Xeq", "crossings",
                                      "crossings_uncapped", "X_at_crossing"])
    return {"_corners": tab, "R4_corners_Xeq_min": tab.X_eq.min(), "R4_corners_Xeq_max": tab.X_eq.max(),
            "R4_corners_S1_end_min": tab["S1_at_0.95Xeq"].min(),
            "R4_corners_S1_end_max": tab["S1_at_0.95Xeq"].max(),
            "_corners_S1": tab["S1_at_0.95Xeq"].to_numpy(),
            "R4_corners_n_crossings": int(tab.crossings.sum()),
            "R4_corners_n_corners": len(tab), "R4_corners_cap_fraction": 0.95,
            "R4_share_level": SHARE_LEVEL,
            "R4_corners_n_crossings_uncapped": int((tab.crossings_uncapped == 1).sum()),
            "R4_corners_X_cross_min": float(np.min(tab.X_at_crossing.to_numpy())),
            "R4_corners_X_cross_max": float(np.max(tab.X_at_crossing.to_numpy()))}


def reading(d, part, figure, species, kind):
    """``(conversions in %, wt %)`` read from a yield figure, with the axis defects where asked."""
    r = figs_read[(figs_read.part == part) & (figs_read.figure == figure)
                  & (figs_read.quantity == species) & (figs_read.kind == kind)]
    scale = {"5": d["fig5_axis"] if species == "C2H4" else 1.0 / d["fig5_axis"], "4": d["fig4_axis"]}.get(figure)
    if part == "II" and figure in ("4", "6"):
        scale = d["figII_axis"]
    return r.x.astype(float).to_numpy(), r.value.astype(float).to_numpy() * scale


YIELDS = {}


def yields_at(feed, key, conv, species, V_end=3.0, rtol=1e-9):
    """Yield (wt %) of one species at conversions (%) of ``key``: Radau and a root in V_e."""
    memo = (tuple(feed.k), tuple(feed.scheme.inv_Kc), feed.C_tot, key, tuple(conv), species, V_end, rtol)
    if memo in YIELDS:          # rows that change only a reading repeat no integration
        return YIELDS[memo]
    sol = march(feed, V_end, rtol=rtol, dense=True)
    state = lambda V: sol.sol(V)[:-1] * feed.Ft0  # noqa: E731
    out = []
    for x in conv:
        res = find_roots(lambda V: 100 * feed.conversion(state(V), key) - x, 1e-6, V_end, n_scan=40, log=True)
        if len(res["roots"]) != 1:
            raise RuntimeError(f"{key} conversion {x} %: {res['message']}")
        out.append(float(feed.wt_pct(state(res["roots"][0]), species)))
    YIELDS[memo] = np.array(out)
    return YIELDS[memo]


def fig_feed(d, case, t_c, P):
    """Feed of a case of R6: ``5:7e12``, ``5:7e13``, ``5:E`` (part II Fig. 5), ``4:P``, ``4:E`` (part I Fig. 4)."""
    if case.startswith("5"):
        kw = {"5:7e13": {"row12": float(T6_A12)}, "5:E": {"row2": "E"}}.get(case, {})
        return Feed(table6_scheme(d, "nB_E", t_c, **kw), FEED_B, TC["dilution"], t_c + d["t_shift"], P)
    rows, rx = mixture_reactions(d)
    A, E = rows.A.astype(float).to_numpy().copy(), rows.E.astype(float).to_numpy().copy()
    if case == "4:E":
        A[5], E[5] = line_AE("I3", "k5", d)
    elif case in FACTORS_4:
        A[5] *= FACTORS_4[case]
    sch = Scheme(rx, A, E, rows.dagger == "1", Kc_forms(t_c, d["R"]), R=d["R"])
    return Feed(sch, FEED_M, TC["dilution"], t_c + d["t_shift"], P)


FACTORS_4 = {"4:x0": 0.0, "4:x10": 10.0}   # the propane value of C3H6 = C2H2 + CH4 times 0 and times 10 (R6)
T6_A12 = mix[(mix.part == "II") & (mix.no == "12")].A.iloc[0]      # as printed: 7.0e13
CASES = {"5:7e12": ("n-C4H10", "C2H4"), "5:7e13": ("n-C4H10", "C2H4"), "5:E": ("n-C4H10", "C3H6"),
         "4:P": ("C3H8", "C3H6"), "4:E": ("C3H8", "C3H6")}


def figures(d, full=False):
    """R6: the mixture schemes against the printed yield curves; ``full`` adds the condition corners.

    The three yields at ``X_B`` are pymrm values in the full run; the break rows take them from the
    Radau route, which agrees far within the claims' tolerance, and the row without extrapolation
    solves the first of them with pymrm."""
    out, tabs = {}, {}
    x5, a5 = reading(d, "II", "5", "C2H4", "calculated")
    _, m5 = reading(d, "II", "5", "C2H4", "measured")
    x4, m4 = reading(d, "I", "4", "C3H6", "measured")
    for case, (key, sp) in CASES.items():
        conv = x5 if case.startswith("5") else x4
        feed = fig_feed(d, case, TC["t_c"], TC["P"])
        tabs[case] = yields_at(feed, key, conv, sp)
        if full:
            tabs[case + " corners"] = np.array([yields_at(fig_feed(d, case, *c), key, conv, sp)
                                                for c in FIG_CORNERS])
    i = int(np.where(x5 == X_B)[0][0])
    gaps = []
    for case, name in (("5:7e12", "R6_fig5_C2H4_row12_7e12"), ("5:7e13", "R6_fig5_C2H4_row12_printed"),
                       ("5:E", "R6_fig5_C3H6_row2_ethane")):
        key, sp = CASES[case]
        out[name] = tabs[case][i]
        if full or (case == "5:7e12" and not d["extrapolate"]):
            q, _, _ = at_conversion(fig_feed(d, case, TC["t_c"], TC["P"]), key, X_B / 100,
                                    lambda feed, F, ext, L: [feed.wt_pct(F, sp)], d, window=(1e-3, 1.0))
            out[name] = q[1]
            gaps.append(abs(tabs[case][i] / q[1] - 1.0))
    if gaps:
        out["V4_fig5_pymrm_vs_radau_max_rel"] = max(gaps)
    out["R6_fig5_C2H4_authors"], out["R6_fig5_C2H4_measured"] = a5[i], m5[i]
    out["R6_fig5_C3H6_measured"] = reading(d, "II", "5", "C3H6", "measured")[1][i]
    out["R6_fig5_printed_over_authors"] = out["R6_fig5_C2H4_row12_printed"] / a5[i]
    out["R6_fig5_7e12_over_authors"] = out["R6_fig5_C2H4_row12_7e12"] / a5[i]
    for x, m, p, e in zip(x4, m4, tabs["4:P"], tabs["4:E"]):
        tag = f"{x:.1f}".replace(".", "p")
        out[f"R6_fig4_C3H6_measured_X{tag}"] = m
        out[f"R6_fig4_C3H6_propane_value_X{tag}"] = p
        out[f"R6_fig4_C3H6_ethane_value_X{tag}"] = e
    late = x4 >= 50.0
    out["R6_fig4_measured_over_ethane_min"] = float((m4 / tabs["4:E"])[late].min())
    out["R6_fig4_measured_over_ethane_max"] = float((m4 / tabs["4:E"])[late].max())
    out["R6_fig4_propane_over_measured_max"] = float((tabs["4:P"] / m4).max())
    i4 = int(np.where(x4 == 75.0)[0][0])
    for case, tag in (("4:x0", "zero"), ("4:x10", "tenfold")):
        out[f"R6_fig4_C3H6_{tag}_value_X75p0"] = float(
            yields_at(fig_feed(d, case, TC["t_c"], TC["P"]), "C3H8", x4, "C3H6")[i4])
    # part II Figs 4 (50/50 n-/iso-butane) and 6 (ethane-propane-n-butane): ethylene at the authors' point
    for fig, col, fd in (("4", "nB_iB", FEED_IB), ("6", "nB_E_P", FEED_T)):
        xf, af = reading(d, "II", fig, "C2H4", "calculated")
        out[f"R6_figII{fig}_C2H4_authors"] = float(af[0])
        for tag, a12 in (("row12_7e12", ROW12_USED), ("row12_printed", float(T6_A12))):
            sch = table6_scheme(d, col, TC["t_c"], row12=a12)
            out[f"R6_figII{fig}_C2H4_{tag}"] = float(yields_at(
                Feed(sch, fd, TC["dilution"], TC["t_c"] + d["t_shift"], TC["P"]), "n-C4H10", xf, "C2H4")[0])
    out["_figs"] = tabs
    return out


def v2(d):
    """Reaction 1 alone, irreversible: closed form against pymrm, observed order."""
    feed = Feed(ethane_scheme({**d, "reverse1": False}, only_r1=True), FEED_E, TC["dilution"],
                TC["t_c"] + d["t_shift"], TC["P"])
    V06 = closed_form_irreversible(feed, feed.k[0], X_E, expansion=d["expansion"])
    X_n = lambda n: feed.conversion(PlugFlow(feed, n=n).solve(V06).outlet()[0], "C2H6")  # noqa: E731
    vals = {}
    for n in sorted(set(d["order_ns"])):
        # order_pairs: each level reports 2 X(2n) - X(n), a second-order value
        vals[n] = 2 * X_n(2 * n) - X_n(n) if d["order_pairs"] else X_n(n)
    ns = d["order_ns"]
    out = {"TC_eth_r1only_irrev_Ve_X0p6_l": V06}
    q = np.array([vals[n] for n in ns])
    diff = abs(q[-1] - q[-2])
    out["V2_finest_difference_over_roundoff"] = diff / (ns[-1] * np.finfo(float).eps * abs(q[-1]))
    if len(set(ns)) > 1:
        oo = observed_orders(lambda n: vals[n], ns)
        out["V2_order_min"] = float(np.min(oo["orders"]))
        out["V2_order_max"] = float(np.max(oo["orders"]))
        out["V2_closed_form_gap"] = abs(richardson(q[-4:]) - X_E)
        out["_v2_vals"] = vals
    return out


def v3(d):
    """Reaction 1 alone, reversible: quadrature and X_eq against pymrm."""
    feed = Feed(ethane_scheme(d, only_r1=True), FEED_E, TC["dilution"],
                TC["t_c"] + d["t_shift"], TC["P"])
    Kc1 = Kc_at(TC["t_c"])["C2H6 = C2H4 + H2"]
    out = {"TC_eth_r1only_Xeq": equilibrium_conversion(feed, Kc1),
           "TC_eth_r1only_rev_Ve_X0p6_l": quadrature_reversible(feed, feed.k[0], Kc1, X_E)}
    q, _, _ = at_conversion(feed, "C2H6", X_E, lambda *a: [], d)
    out["V3_pymrm_vs_quadrature_rel"] = abs(q[0] / out["TC_eth_r1only_rev_Ve_X0p6_l"] - 1.0)
    pf = PlugFlow(feed, n=LADDER[0]).solve(50.0)
    F = pf.outlet()[0]
    C = feed.concentrations(F)
    sch = feed.scheme
    Q = C[sch.index("C2H4")] * C[sch.index("H2")] / C[sch.index("C2H6")]
    out["V3_equilibrium_gap"] = abs(Q / Kc_at(d["kc_check_t"])["C2H6 = C2H4 + H2"] - 1.0)
    return out


def radau_check(d, out):
    """The extrapolated pymrm states against scipy Radau at the same volume."""
    gaps, gaps2 = [], []
    for feed, V, sp, X, names in (
            (out["_eth_feed"], out["TC_eth_Ve_X0p6_l"], "C2H6", X_E,
             [f"TC_eth_wt_pct_{s}_X0p6" for s in ETH_SP]),
            (out["_mix_feed"], out["TC_mix_Ve_Xp0p75_l"], "C3H8", X_P,
             [f"TC_mix_wt_pct_{s}_Xp0p75" for s in MIX_SP])):
        F, _ = march(feed, V, rtol=1e-12)
        F2, _ = march(feed, V, rtol=d["radau_rtol2"])
        spp = ETH_SP if sp == "C2H6" else MIX_SP
        gaps.append(abs(feed.conversion(F, sp) - X))
        gaps += [abs(feed.wt_pct(F, s) / out[nm] - 1.0) for s, nm in zip(spp, names)]
        gaps2 += [abs(feed.wt_pct(F2, s) / feed.wt_pct(F, s) - 1.0) for s in spp]
    return {"V4_pymrm_vs_radau_max_rel": max(gaps), "V4_radau_tolerance_gap_max_rel": max(gaps2)}


def study(parts=("tables", "eth", "mix", "corners", "figs", "v2", "v3", "radau"), **defects):
    """Every result of the page with the defects given; the break rows call this."""
    out = tables(**defects) if "tables" in parts else {}
    out.update(reactor(parts, **defects))
    return out


# %%
base = study()

# %% [markdown]
# ### Break rows, run before the claims
#
# Each row injects one defect through an argument of `study` (above) and reruns the
# parts it touches; the next cells assert the page's functions against independent check
# values (V6), some of which are values these rows produce.

# %%
ROWS = [
    ("R = 1.987e-3 kcal/(mol K) everywhere", dict(R=1.987e-3), ("tables", "eth", "mix", "figs", "v2", "v3")),
    ("T = t + 273 K everywhere", dict(t_shift=-0.15), ("tables", "corners", "v3")),
    ("part I Table 3 k8 read with 10^11", dict(k8_A=7.083e11), ("tables", "eth")),
    ("standard error taken as 2k/t", dict(se_factor=2.0), ("tables",)),
    ("band 1.645 (one-sided 95 %) for 1.96", dict(z=1.645), ("tables",)),
    ("E_app as the unweighted mean of E1, E2", dict(eapp="mean"), ("tables",)),
    ("F without degrees of freedom", dict(f_dof=False), ("tables",)),
    ("F_crit at the 90 % level", dict(alpha=0.90), ("tables",)),
    ("A compared by mantissa only", dict(mantissa_only=True), ("tables",)),
    ("superposed A read one printed unit high", dict(A_slip=1), ("tables",)),
    ("ethane reaction 2 integrated as C2H6 -> C3H8 + CH4", dict(eth_r2_one=True), ("tables", "eth")),
    ("superposed rows compared on A and reaction only", dict(compare=("A", "reaction")), ("tables",)),
    ("part I Table 7 row 4 as printed (C3H6 -> 3C2H4)", dict(row4_printed=True), ("tables", "mix")),
    ("reverse step of reaction 1 dropped", dict(reverse1=False), ("eth",)),
    ("share read locally (outlet r1 over ethane consumption)", dict(share="local"), ("eth", "corners")),
    ("plug-flow values from 4000 cells, not extrapolated", dict(extrapolate=False),
     ("eth", "mix", "figs", "v3", "radau")),
    ("closed form without the mole-number change", dict(expansion=False), ("v2",)),
    ("each level extrapolated from its own pair (second order)", dict(order_pairs=True), ("v2",)),
    ("one grid six times in the order ladder", dict(order_ns=(2000,) * 6), ("v2",)),
    ("equilibrium check against K_c1 at 825 C", dict(kc_check_t=825.0), ("v3",)),
    ("polyfit route at T = t + 273", dict(t_shift_polyfit=-0.15), ("tables",)),
    ("central difference with R = 1.987e-3", dict(R_cd=1.987e-3), ("tables",)),
    ("implied 775 C value with E one half-unit high", dict(E_shift_implied=0.005), ("tables",)),
    ("one-sided band taken as 1.96", dict(z_one=1.96), ("tables",)),
    ("corner sweep stopped at 0.95 X_eq", dict(sweep_cap=True), ("corners",)),
    ("iso-butane k8, k12, k15 lines counted as testable", dict(ibu_two_point=False), ("tables",)),
    ("part I Fig. 2 points read one decade low", dict(fig2_axis=0.1), ("tables",)),
    ("part II Figs 4 and 6 ethylene read on an axis 0.4 times too low", dict(figII_axis=0.4), ("figs",)),
    ("part II Fig. 5 read with its two axes swapped", dict(fig5_axis=0.1), ("figs",)),
    ("part I Fig. 4 propylene read on the ethylene axis", dict(fig4_axis=2.5), ("figs",)),
    ("part II Table 6 row 4 without footnote (a)", dict(footnote_a=False), ("figs",)),
    ("Radau second run at rtol 1e-4", dict(radau_rtol2=1e-4), ("eth", "mix", "radau")),
]
claims.define_rows([label for label, _, _ in ROWS])
RESULTS = {}
for label, kw, parts in ROWS:
    with np.errstate(all="ignore"):
        RESULTS[label] = study(parts, **kw)
print(f"{len(ROWS)} break rows run")

# %%
# V6: the page's functions against the independent check values (a second route at TC)
computed = {k: v for k, v in base.items() if not k.startswith("_")}
computed.update({
    "R1_break_k8_e11_800_dev_SE": RESULTS["part I Table 3 k8 read with 10^11"]["R1_eth_k8_800_dev_SE"],
    "R2_break_Eapp_unweighted_mean_kcal":
        RESULTS["E_app as the unweighted mean of E1, E2"]["R2_pro_Eapp_T5weights_kcal"],
    "R2_break_F_no_dof": RESULTS["F without degrees of freedom"]["R2_ibu_F"],
    "TC_Ctot_mol_per_l": base["_eth_feed"].C_tot,
    "TC_eth_steam_mol_per_s": base["_eth_feed"].steam,
    "TC_mix_F_C3H8_0_mol_per_s": base["_mix_feed"].F0[base["_mix_feed"].scheme.index("C3H8")],
    "TC_break_eth_Ve_X0p6_no_reverse_l": RESULTS["reverse step of reaction 1 dropped"]["TC_eth_Ve_X0p6_l"],
    "TC_break_eth_share_r1_no_reverse": RESULTS["reverse step of reaction 1 dropped"]["TC_eth_share_r1_X0p6"],
    "TC_break_eth_wt_pct_C3H6_k8_e11": RESULTS["part I Table 3 k8 read with 10^11"]["TC_eth_wt_pct_C3H6_X0p6"],
    "TC_break_mix_row4_printed_C_excess_frac":
        RESULTS["part I Table 7 row 4 as printed (C3H6 -> 3C2H4)"]["TC_mix_C_excess_frac"],
})
for i, c in enumerate(("k1", "k2", "k5", "k6", "k8")):
    computed[f"TC_eth_{c}_800"] = base["_eth_feed"].k[i]
check_names = list(load_data("check_values.csv", page=PAGE).name)
dev_cv = assert_check_values({n: computed[n] for n in check_names}, page=PAGE)
print(f"{len(dev_cv)} check values reproduced; largest relative deviation "
      f"{max(abs(v) for v in dev_cv.values()):.1e}")

# %% [markdown]
# ## Results
#
# ### R1. The Arrhenius lines against the estimates they summarise

# %%
pairs = base["_pairs"]
show(pairs, "c28r1", {"dev_SE": "{:.3f}"})
outside = pairs[np.abs(pairs.dev_SE) >= Z95]
inside = pairs[np.abs(pairs.dev_SE) < Z95]
display(Markdown(
    f"Of the {base['R1_n_comparisons']} estimate-line pairs, {base['R1_n_within_z95']} lie within "
    f"{Z95:.2f} standard errors of their printed line, but {base['R1_n_two_point_pairs']} of them "
    "sit on lines drawn through only two estimates and pass by construction, so they test the "
    "transcription only: ethane $k_2$, $k_5$, $k_6$ at 800 and 825 °C (the two-point line gives the "
    f"printed $E$ within {TWO_POINT_TOL:.0f} half-units, table below) and iso-butane $k_8$, $k_{{12}}$, "
    "$k_{15}$ at 775 °C, whose activation energies \"were based upon the results at 775 and 800°C only\" "
    f"(part II p. 611). Of the {base['R1_n_testable']} testable pairs "
    f"{base['R1_n_within_z95_testable']} lie inside; a two-sided {Z95:.2f} band leaves "
    f"{base['R1_expected_misses']:.2f} misses to chance over {base['R1_n_testable']} pairs. The "
    f"one outside is ethane "
    f"{outside.k.iloc[0]} at {outside.T_C.iloc[0]} °C, at {outside.dev_SE.iloc[0]:.2f} SE; the "
    f"largest inside is {inside.dev_SE.abs().max():.2f} SE. With the part I Table 3 exponent of "
    f"$k_8$ read as 11 (it reads like 11 at low resolution) the line would sit "
    f"{RESULTS['part I Table 3 k8 read with 10^11']['R1_eth_k8_800_dev_SE']:.1f} SE from the "
    "800 °C estimate: the exponent is 13, as part I Table 7 row 10 and part II Table 6 row 5 "
    "also print."))

# %%
tp = pd.DataFrame([(c, LINES[("I3", c)].E, base[f"R1_eth_{c}_E2pt_kcal"],
                    base[f"R1_eth_{c}_E2pt_halfunits"], LINES[("I3", c)].A,
                    base[f"R1_eth_{c}_A2pt"], base[f"R1_eth_{c}_A2pt_halfunits"])
                   for c in ("k1", "k2", "k5", "k6", "k8")],
                  columns=["k", "E printed", "E two-point", "E half-units", "A printed",
                           "A two-point", "A half-units"])
show(tp, "c28tp", {"E two-point": "{:.4f}", "E half-units": "{:.2f}", "A two-point": "{:.4g}",
                   "A half-units": "{:.1f}"})
display(Markdown(
    "Part I p. 603: \"at 775°C ... only $k_1$ and $k_5$ were estimated\". The lines through "
    "the two Table 2 estimates reproduce the printed $E$ of $k_2$, $k_5$ and $k_6$ within "
    f"{base['R1_two_point_max_abs_halfunits_k2_k5_k6']:.2f} half-units of the last printed "
    f"digit; those of $k_1$ and $k_8$ miss by {base['R1_eth_k1_E2pt_halfunits']:.0f} and "
    f"{base['R1_eth_k8_E2pt_halfunits']:.0f} half-units, so the printed $k_1$ and $k_8$ lines "
    "rest on more than these two estimates. Read as unweighted least squares in $\\ln k$, the printed lines "
    f"imply 775 °C estimates of {base['R1_eth_k1_implied_k775']:.4f} 1/s for $k_1$ and "
    f"{base['R1_eth_k8_implied_k775']:.3f} l/(mol s) for $k_8$, "
    f"{base['R1_eth_k1_implied_k775_over_line']:.4f} and "
    f"{base['R1_eth_k8_implied_k775_over_line']:.4f} times the line there; one half-unit of the "
    f"printed $E$ moves them by {100 * base['R1_eth_k1_implied_k775_rel_per_halfunit_E']:.2f} %. "
    "Part I Fig. 2 confirms it: the ethane estimates it plots at 775 °C are those of $k_1$ and $k_8$, read here as "
    f"{base['R1_fig2_eth_k1_775']:.2f} 1/s and {base['R1_fig2_eth_k8_775']:.1f} l/(mol s) with a reading "
    "error of about 6 %. Page 603 points the same way: the weights of acetylene, butadiene and propane were set "
    "to zero at 775 °C, and $k_5$ belongs to the step that makes acetylene. So \"$k_5$\" there should very "
    "probably read \"$k_8$\"."))

# %% [markdown]
# ### R2. Stated statistics and derived numbers recomputed

# %%
P_EAPP, P_F, P_FCRIT = (stated.loc[q, "value"] for q in ("E_app_propane_k1_k2", "F_ibutane_775",
                                                         "F_crit_tabulated"))
_t5 = est[(est.part == "I") & (est.table == "5")].set_index(["model", "coefficient"])
_form = eqc[eqc.kind == "form"].set_index("reaction")
P_T3, P_T11 = _t5.loc[("I", "k3"), "t"], _t5.loc[("II", "k11"), "t"]
P_DU1, P_DU5 = _form.loc["C2H6 = C2H4 + H2", "dU"], _form.loc["C3H6 = C2H2 + CH4", "dU"]
display(Markdown(
    f"- **Apparent activation energy** of propane reactions 1 + 2 with the Table 5 estimates as "
    f"weights: {base['R2_pro_Eapp_T5weights_kcal']:.3f} kcal/mol against the printed {P_EAPP}, "
    f"{base['R2_pro_Eapp_halfunits']:.2f} half-units; with the Table 6 lines it changes by "
    f"{base['R2_pro_Eapp_T_span_kcal']:.4f} kcal/mol from 775 to 825 °C. The unweighted mean "
    f"of $E_1$ and $E_2$ would be "
    f"{RESULTS['E_app as the unweighted mean of E1, E2']['R2_pro_Eapp_T5weights_kcal']:.3f}.\n"
    f"- **F test** (part II p. 611): $F$ = {base['R2_ibu_F']:.3f} "
    f"({base['R2_ibu_F_halfunits_vs_print']:.2f} half-units from the printed {P_F}); "
    f"$F_{{0.95}}(102, 103)$ = {base['R2_ibu_Fcrit95_102_103']:.3f} against the printed "
    f"\"tabulated value of {P_FCRIT}\" ({base['R2_ibu_Fcrit_halfunits_vs_print']:.1f} half-units off), "
    f"while $F_{{0.95}}(120, 120)$ = {base['R2_ibu_Fcrit95_120_120']:.3f}, the nearest common "
    "table entry. The verdict (reject model I) holds with either.\n"
    f"- **$t$ statements:** ethane model III, {base['R2_eth_m3_n_t_beyond_z']} of "
    f"{len(base['_t_eth'])} $|t|$ beyond {Z95:.2f} (part I p. 603, \"significant\"); propane "
    f"model I, {base['R2_pro_m1_n_t_beyond_z']} of {base['R2_pro_m1_n_t']} against \"All the "
    "estimated parameters of Model I were highly significant at the 95% confidence level\" "
    f"(p. 606): $k_3$ has $t$ = {P_T3}. Against the one-sided band {base['R2_z95_one_sided']} all "
    f"{base['R2_pro_m1_n_t_beyond_one_sided']} of {base['R2_pro_m1_n_t']} pass, and the paper itself adds "
    "that \"k3 is less accurately determined than the other parameters\" (part I p. 605): the "
    f"papers do not say which test was used. Propane model II $k_{{11}}$ ($t$ = {P_T11}) is "
    f"{base['R2_pro_m2_k11_t_minus_z_halfunits']:.2f} half-units of its printed digit beyond "
    f"{Z95:.2f}: undecidable at the printed precision.\n"
    f"- **Ethane model II rejected:** its $k_6$ two-point line has $E$ = "
    f"{base['R2_eth_m2_k6_E2pt_kcal']:.3f} kcal/mol, the 825 °C estimate "
    f"{base['R2_eth_m2_k6_diff_SE800']:.3f} SE above the 800 °C one: no temperature "
    "dependence, as the paper says.\n"
    f"- **Equilibrium constants:** the part II forms give "
    f"{min(base[f'R2_{l}_partII_over_partI_{t}'] for l in ('Kc1', 'Kc5') for t in (775, 800, 825)):.4f} "
    f"to {max(base[f'R2_{l}_partII_over_partI_{t}'] for l in ('Kc1', 'Kc5') for t in (775, 800, 825)):.4f} "
    f"times the part I tables; {base['R2_Kc_n_outside_band']} of 6 ratios fall outside the "
    "rounding band of the part II constants. The van 't Hoff energies of the part I tables are "
    f"{base['R2_Kc1_vantHoff_dU_kcal']:.2f} (reaction 1) and {base['R2_Kc5_vantHoff_dU_kcal']:.2f} "
    f"kcal/mol (reaction 5), against part II's printed {P_DU1} and {P_DU5}."))

# %% [markdown]
# ### R3. The superposition, row by row

# %%
show(base["_book"].fillna(""), "c28r3")
display(Markdown(
    f"Part I Table 7: {base['R3_partI_T7_identical']} of {base['R3_partI_T7_rows']} rows are "
    "identical in $A$ and $E$ to the cited single-feed entry (reaction too, with row 4 printed "
    "\"C3H6 -> 3C2H4\" and read as 2C3H6 -> 3C2H4: as printed it would count "
    f"{RESULTS['part I Table 7 row 4 as printed (C3H6 -> 3C2H4)']['R3_partI_T7_identical']}); row 7 has $A$ "
    f"{base['R3_factor_T7_row7_Pstar']:.4f} times propane's (\"P*\"). Table 7 holds "
    f"{base['R3_T7_reactions_in_union']} of the {base['R3_union_ethane_propane_reactions']} "
    "distinct reactions of ethane model III and propane model I: it drops 2C2H6 → C3H8 + CH4. "
    f"Part II Table 6: {base['R3_partII_T6_identical']} of {base['R3_partII_T6_rows']} rows "
    f"identical, {base['R3_partII_T6_A_differs']} with a different $A$ and "
    f"{base['R3_partII_T6_E_differs']} with a different $E$ (row 1, {LINES[('II3', 'k10')].E} "
    f"against part I's {LINES[('I3', 'k1')].E}, a factor {base['R3_k_factor_800_E65p21_vs_65p20']:.4f} on $k$ at 800 °C). The "
    "frequency factors differ by factors "
    f"{base['R3_factor_2C2H6_row4_Estar']:.3f} (row 4), {base['R3_factor_butene_row11_Pstar']:.4f} "
    f"(row 11), {base['R3_factor_row12_Bstar']:.3f} (row 12), {base['R3_factor_row13_Bstar']:.4f} "
    f"(row 13) and {base['R3_factor_row19_iBstar']:.4f} (row 19). The text names only (12), (13) "
    "and (19), \"slightly adapted\". The word alone does not decide about row 12: part I p. 606 also calls the "
    "butene row (part I row 7), with a factor of "
    f"{base['R3_factor_T7_row7_Pstar']:.2f}, \"slightly adapted\". Part II Fig. 5 does decide: the exponent is very "
    f"probably a misprint for 12, which gives a factor {base['R3_factor_row12_used']:.3f} (R6). Rows 4 and 11 are "
    "starred in the source column. "
    "Footnotes (a) and (b) of Table 6 read \"" + stated.loc["T6_footnote_a_A", "quote"] + "\" (row 4, "
    "the n-butane-ethane mixture) and \"" + stated.loc["T6_footnote_b_A", "quote"] + "\" (row 11, the "
    "n-butane-propane mixture): there those two rows are unadapted, and the counts use the main "
    "column. Part II "
    f"Table 5 gives $k_7$ $E$ = {LINES[('II5', 'k7')].E} citing i-butane, whose value is "
    f"{LINES[('II3', 'k8')].E} (factor {base['R3_k_factor_800_E35p50_vs_35p00']:.4f} on $k$ at "
    f"800 °C); Table 6 row 16 prints {mix[(mix.part == 'II') & (mix.no == '16')].E.iloc[0]}."))

# %%
k_eth, k_pro = base["R3_k_C3H6_eth_800"], base["R3_k_C3H6_pro_800"]
display(Markdown(
    "**Where the single-feed schemes disagree.** C3H6 ⇌ C2H2 + CH4 is in both single-feed "
    f"schemes: at 800 °C the ethane regression gives $k$ = {k_eth:.2f} 1/s, the propane scheme "
    f"{k_pro:.4f} 1/s, {base['R3_C3H6_C2H2_ethane_over_propane_k_800']:.1f} times apart. The "
    "propane value was \"estimated by trial and error\" (part I p. 605) and carries no $t$; it "
    f"lies {base['R3_C3H6_pro_below_eth_SE_800']:.2f} standard errors of the ethane estimate from it "
    f"({base['R3_C3H6_pro_below_eth_SE_825']:.2f} at 825 °C). The "
    "superposition takes the propane value (Table 7 row 6, \"P\", itself one of the two constants "
    "set by trial and error, part I p. 605). The reason given for the superposition, greater accuracy "
    "in the feed where a reaction matters more (part II p. 615), is not visible in these numbers: the "
    "ethane estimate has the $t$ value. R5 shows what the other choice would do, and R6 holds both "
    "against the measured yields."))

# %% [markdown]
# ### R4. Ethane model III in plug flow at the test condition

# %%
ef = base["_eth_feed"]
display(Markdown(
    f"At 800 °C, 2.0 atm and 0.4 kg/kg the ethane conversion reaches {X_E} at $V_e$ = "
    f"{base['TC_eth_Ve_X0p6_l']:.4f} l for 100 mol/h (the conversion at 1 l is "
    f"{base['TC_eth_X_at_Ve_1l']:.4f}). There reaction 1 has produced a cumulative share "
    f"$S_1$ = {base['TC_eth_share_r1_X0p6']:.4f} of the ethane converted, "
    f"{base['R4_S1_minus_level']:.4f} above 0.90. The local readings are lower: "
    f"{base['TC_eth_local_ethane_share_r1_X0p6']:.4f} of the ethane consumption rate and "
    f"{base['TC_eth_local_r1_fraction_X0p6']:.4f} of all reaction rates at that point. "
    f"The reverse step matters: $Q_1/K_{{c1}}$ = {base['TC_eth_Q1_over_Kc1_X0p6']:.4f}, and "
    "without it the volume would be "
    f"{RESULTS['reverse step of reaction 1 dropped']['TC_eth_Ve_X0p6_l']:.4f} l. Yields (wt %): "
    + ", ".join(f"{s} {base[f'TC_eth_wt_pct_{s}_X0p6']:.3f}" for s in ETH_SP) + "."))
show(base["_corners"], "c28corn", {"X_eq": "{:.4f}", "S1_at_0.95Xeq": "{:.4f}"})
display(Markdown(
    f"Over the {len(CORNERS)} corners of the ethane runs' conditions (775 to 825 °C, 1.5 and "
    "2.0 atm, dilution 0.4 and 1.0; Radau route), from 1 % conversion to 0.95 of the "
    "equilibrium conversion of reaction 1 alone "
    f"({base['R4_corners_Xeq_min']:.3f} to {base['R4_corners_Xeq_max']:.3f}), `find_roots` finds "
    f"{base['R4_corners_n_crossings']} crossings of $S_1$ = {SHARE_LEVEL:.2f} in all windows together; "
    "at the window end $S_1$ is "
    f"{base['R4_corners_S1_end_min']:.3f} to {base['R4_corners_S1_end_max']:.3f}. That absence is a "
    f"property of the window, capped at {base['R4_corners_cap_fraction']} of the equilibrium conversion: "
    "marching to the end of the 60 l scan instead, `find_roots` finds exactly one crossing in "
    f"{base['R4_corners_n_crossings_uncapped']} of the {base['R4_corners_n_corners']} corners, at ethane "
    f"conversions {base['R4_corners_X_cross_min']:.3f} to {base['R4_corners_X_cross_max']:.3f}, past the "
    "equilibrium conversion of reaction 1 alone. Read as the "
    "cumulative share of the ethane conversion, \"roughly 90%\" (p. 603) holds up to those "
    "conversions. \"More than 90% of the total reaction rate\" (p. 602) is a statement about rates: "
    "the share of all reaction rates at the page condition, "
    f"{base['TC_eth_local_r1_fraction_X0p6']:.3f}, is the reading that matches \"of the total reaction "
    "rate\", and the local share of the ethane consumption rate, "
    f"{base['TC_eth_local_ethane_share_r1_X0p6']:.3f}, is the sensitivity if the paper meant ethane only. "
    "As the share of all reaction rates at a point the statement holds up to an ethane conversion of "
    f"{base['R4_X_all_rates_share_level']:.2f} at the page condition; the paper names no conversion. The sweep integrates with scipy Radau, not pymrm."))

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].axhspan(-Z95, Z95, color="0.9")
for lab, mk in (("eth", "o"), ("pro", "s"), ("ibu", "^")):
    sub = pairs[pairs.feed == lab]
    ax[0].plot(sub.index, sub.dev_SE, mk, label={"eth": "ethane (I T2/T3)", "pro": "propane (I T5/T6)",
                                                  "ibu": "i-butane (II T2/T3)"}[lab])
ax[0].set_xticks(pairs.index, [f"{r.k} {r.T_C}" for r in pairs.itertuples()], rotation=90, fontsize=7)
ax[0].set_ylabel("(line - estimate) / SE")
ax[0].legend(fontsize=8)
pf = base["_eth_pf"]
Fc = pf.u[:, :-1] * ef.Ft0
Xc = ef.conversion(Fc, "C2H6")
m = Xc > 0.01
S1c = pf.u[m, -1] * ef.Ft0 / (ef.F0[0] - Fc[m, 0])
loc = np.array([ethane_q(ef, f, 0.0, 0.0)[1] for f in Fc[m]])
fr = np.array([ethane_q(ef, f, 0.0, 0.0)[2] for f in Fc[m]])
ax[1].plot(Xc[m], S1c, label="cumulative $S_1$")
ax[1].plot(Xc[m], loc, "--", label="local, of ethane consumption")
ax[1].plot(Xc[m], fr, ":", label="local, of all rates")
ax[1].axhline(SHARE_LEVEL, color="k", lw=0.8)
ax[1].set_xlabel("ethane conversion (pymrm, 4000 cells, to $L$ at X = 0.6)")
ax[1].set_ylabel("share of reaction 1")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R5. The ethane-propane scheme at the test condition
#
# The feed and dilution of part I Fig. 4 (50/50 wt %, 0.4 kg/kg) at the page's temperature and
# pressure, with each of the two constants of C3H6 ⇌ C2H2 + CH4. R6 compares with the figure.

# %%
display(Markdown(
    f"Propane conversion {X_P} is reached at $V_e$ = {base['TC_mix_Ve_Xp0p75_l']:.4f} l per kg/h, "
    f"with ethane conversion {base['TC_mix_X_ethane_at_Xp0p75']:.4f}. Yields (wt %): "
    + ", ".join(f"{s} {base[f'TC_mix_wt_pct_{s}_Xp0p75']:.3f}" for s in MIX_SP) + ". "
    f"With row 6 (C3H6 ⇌ C2H2 + CH4) from the ethane fit instead, propylene falls from "
    f"{base['TC_mix_wt_pct_C3H6_Xp0p75']:.2f} to {base['TC_mix_row6E_wt_pct_C3H6_Xp0p75']:.2f} wt % "
    f"(by {base['R5_row6E_C3H6_drop_wt_pct']:.2f}), acetylene rises to "
    f"{base['TC_mix_row6E_wt_pct_C2H2_Xp0p75']:.2f} and butadiene to "
    f"{base['TC_mix_row6E_wt_pct_C4H6_Xp0p75']:.2f} wt %. With row 7 unadapted (propane's $A$), "
    f"butene rises from {base['TC_mix_wt_pct_C4H8_Xp0p75']:.3f} to "
    f"{base['TC_mix_row7P_wt_pct_C4H8_Xp0p75']:.3f} wt %. The superposition's choice of source "
    "for row 6 decides the propylene yield of the mixture."))

# %% [markdown]
# ### R6. The printed yield curves decide two questions
#
# Part I Fig. 4 and part II Fig. 5 print measured yields against conversion as curves and the
# authors' own calculated yields as points. The temperature and pressure profiles behind them are
# not printed, so the page integrates at 800 °C and 2 atm and repeats each case at 750 and 850 °C
# with 1.5 and 2.3 atm: at a given conversion the yields change little (ranges in the
# tables, bars in the figure). Two questions are put to the printed figures: which exponent row 12 of part II Table 6 has, and which constant
# of C3H6 ⇌ C2H2 + CH4 a mixture needs.

# %%
figs = base["_figs"]
span = lambda case: np.vstack([figs[case], figs[case + " corners"]])  # noqa: E731
rng = lambda case: [f"{lo:.1f} to {hi:.1f}" for lo, hi in zip(span(case).min(axis=0), span(case).max(axis=0))]  # noqa: E731
x5, a5 = reading(DEFAULTS, "II", "5", "C2H4", "calculated")
m5 = reading(DEFAULTS, "II", "5", "C2H4", "measured")[1]
x4, m4 = reading(DEFAULTS, "I", "4", "C3H6", "measured")
xa4, a4 = reading(DEFAULTS, "I", "4", "C3H6", "calculated")
show(pd.DataFrame({"n-butane conversion, %": x5, "ethylene measured, wt %": m5, "calculated by the authors": a5,
                   "row 12 with 7.0e12": figs["5:7e12"], "range over T and P": rng("5:7e12"),
                   "row 12 as printed, 7.0e13": figs["5:7e13"], "range over T and P ": rng("5:7e13")}),
     "c28r6a", dict.fromkeys(["n-butane conversion, %", "ethylene measured, wt %", "calculated by the authors",
                              "row 12 with 7.0e12", "row 12 as printed, 7.0e13"], "{:.1f}"))
show(pd.DataFrame({"propane conversion, %": x4, "propylene measured, wt %": m4,
                   "calculated by the authors": [f"{dict(zip(xa4, a4))[x]:.1f}" if x in xa4 else "no point" for x in x4],
                   "propane value": figs["4:P"], "range over T and P": rng("4:P"),
                   "ethane value": figs["4:E"], "range over T and P ": rng("4:E")}),
     "c28r6b", dict.fromkeys(["propane conversion, %", "propylene measured, wt %", "propane value",
                              "ethane value"], "{:.1f}"))

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
grid = np.linspace(5.0, 80.0, 16)
for a_, cases, title in ((ax[0], (("5:7e12", "row 12 with $7.0\\times10^{12}$", "C0"),
                                  ("5:7e13", "row 12 as printed, $7.0\\times10^{13}$", "C3")),
                          "Ethylene, 25/75 n-butane/ethane: the printed row 12 misses"),
                         (ax[1], (("4:P", "propane value of C3H6 ⇌ C2H2 + CH4", "C0"),
                                  ("4:E", "ethane value", "C3")),
                          "Propylene, 50/50 ethane/propane: the ethane value misses")):
    for case, label, colour in cases:
        key, sp = CASES[case]
        a_.plot(grid, yields_at(fig_feed(DEFAULTS, case, TC["t_c"], TC["P"]), key, grid, sp), color=colour,
                label=label)
        c_ = span(case)
        x_ = x5 if case.startswith("5") else x4
        a_.vlines(x_, c_.min(axis=0), c_.max(axis=0), color=colour, lw=4, alpha=0.35)
    a_.set_title(title, fontsize=9)
ax[0].plot(x5, a5, "ks", mfc="none", label="calculated by the authors (II Fig. 5)")
ax[0].plot(x5, m5, "k.", label="their measured curve")
ax[1].plot(xa4, a4, "ks", mfc="none", label="calculated by the authors (I Fig. 4)")
ax[1].plot(x4, m4, "k.", label="their measured curve")
ax[0].set_xlabel("n-butane conversion, %")
ax[1].set_xlabel("propane conversion, %")
ax[0].set_ylabel("wt % of the hydrocarbon feed")
for a_ in ax:
    a_.legend(fontsize=7)
fig.tight_layout()
plt.show()

# %%
FIGII_X = {f: float(reading(DEFAULTS, "II", f, "C2H4", "calculated")[0][0]) for f in ("4", "6")}
display(Markdown(
    f"**Row 12.** At {X_B} % n-butane conversion the authors calculated {base['R6_fig5_C2H4_authors']:.1f} wt % "
    f"ethylene and measured {base['R6_fig5_C2H4_measured']:.1f}. The scheme gives "
    f"{base['R6_fig5_C2H4_row12_7e12']:.1f} with $7.0\\times10^{{12}}$ and {base['R6_fig5_C2H4_row12_printed']:.1f} with "
    f"the printed $7.0\\times10^{{13}}$, {base['R6_fig5_printed_over_authors']:.2f} times their point, and none "
    "of the other conditions brings the printed value near the points. So the exponent 13 is very probably "
    f"a misprint for 12. Part II Figs 4 and 6 say the same ({TC['t_c']:.0f} °C, {TC['P']:.0f} atm): near half "
    f"conversion of n-butane the authors calculated {base['R6_figII4_C2H4_authors']:.1f} wt % ethylene for "
    f"50/50 n-/iso-butane ({FIGII_X['4']:.1f} %) and {base['R6_figII6_C2H4_authors']:.1f} for the ternary feed "
    f"({FIGII_X['6']:.1f} %); the scheme gives {base['R6_figII4_C2H4_row12_7e12']:.1f} and "
    f"{base['R6_figII6_C2H4_row12_7e12']:.1f} with $7.0\\times10^{{12}}$, "
    f"{base['R6_figII4_C2H4_row12_printed']:.1f} and {base['R6_figII6_C2H4_row12_printed']:.1f} with "
    "$7.0\\times10^{13}$. The page integrates $7.0\\times10^{12}$, and the CSV keeps the printed value; outside this "
    "section only the adaptation factor of row 12 in R3 depends on it.\n\n"
    f"**C3H6 ⇌ C2H2 + CH4.** From half conversion on, the measured propylene is "
    f"{base['R6_fig4_measured_over_ethane_min']:.1f} to {base['R6_fig4_measured_over_ethane_max']:.1f} times what "
    "the ethane value gives, and the propane value gives at most "
    f"{base['R6_fig4_propane_over_measured_max']:.2f} times the measured. The feed with 75 wt % ethane "
    f"(part II Fig. 5) says the same: measured propylene {base['R6_fig5_C3H6_measured']:.1f} wt % at "
    f"{X_B} % n-butane conversion, {base['R6_fig5_C3H6_row2_ethane']:.1f} with the ethane value "
    f"({figs['5:E corners'][:, 1].min():.1f} to {figs['5:E corners'][:, 1].max():.1f} over the other conditions). "
    "In these mixtures the measurements rule out the ethane value. They do not fix the constant: at "
    f"{100 * X_P:.0f} % propane conversion the scheme gives {base['R6_fig4_C3H6_zero_value_X75p0']:.1f} wt % "
    f"propylene without this reaction, {base['TC_mix_wt_pct_C3H6_Xp0p75']:.2f} with the propane value and "
    f"{base['R6_fig4_C3H6_tenfold_value_X75p0']:.1f} with ten times it, against "
    f"{base['R6_fig4_C3H6_measured_X75p0']:.1f} measured.\n\n"
    "Limits: the tubes here are isothermal and isobaric, where the authors used the measured profiles; the "
    "readings carry the errors listed with the data; the cause of the remaining excess of propylene is not "
    "established."))

# %% [markdown]
# ### Finding

# %%
display(Markdown(
    f"**The mixture schemes follow from the single-feed fits except for a few adapted frequency factors. Where two "
    "single-feed fits disagree, the yields measured in two mixtures rule out the ethane constant.** "
    f"{base['R1_n_within_z95']} of {base['R1_n_comparisons']} estimate-line pairs lie within "
    f"{Z95:.2f} standard errors, {base['R1_n_within_z95_testable']} of the {base['R1_n_testable']} "
    f"testable ones ({base['R1_n_two_point_pairs']} sit on two-point lines and pass by construction; "
    f"{base['R1_expected_misses']:.2f} misses expected by chance); the one outside is ethane $k_8$ at 800 °C "
    f"({base['R1_eth_k8_800_dev_SE']:.2f} SE). The two-point half-unit counts "
    f"({base['R1_two_point_max_abs_halfunits_k2_k5_k6']:.2f} at most for $k_2$, $k_5$, $k_6$; "
    f"{base['R1_eth_k1_E2pt_halfunits']:.0f} and {base['R1_eth_k8_E2pt_halfunits']:.0f} for $k_1$, "
    "$k_8$) show that a 775 °C estimate entered the $k_1$ and $k_8$ lines, and the 775 °C estimates of ethane "
    "that part I Fig. 2 plots are those of $k_1$ and $k_8$, so \"$k_5$\" on p. 603 should very probably read "
    "\"$k_8$\". "
    f"{base['R3_partI_T7_identical']} of {base['R3_partI_T7_rows']} rows of part I Table 7 and "
    f"{base['R3_partII_T6_identical']} of {base['R3_partII_T6_rows']} rows of part II Table 6 are "
    "identical in $A$ and $E$ to their cited single-feed entries; the others carry adaptation factors from "
    f"{base['R3_factor_butene_row11_Pstar']:.3f} to {base['R3_factor_row12_Bstar']:.2f} on $A$, and "
    "the largest is row 12 as printed; its exponent is very probably a misprint for 12 (factor "
    f"{base['R3_factor_row12_used']:.2f}), because only that value comes near the authors' calculated points of "
    "part II Fig. 5. Where the single-feed schemes of one reaction "
    f"disagree, C3H6 ⇌ C2H2 + CH4, the constants are {base['R3_C3H6_C2H2_ethane_over_propane_k_800']:.1f} "
    "times apart at 800 °C (the propane value was \"estimated by trial and error\", part I p. 605), and the superposition's choice matters: the ethane value would take "
    f"propylene in the 50/50 feed from {base['TC_mix_wt_pct_C3H6_Xp0p75']:.2f} to "
    f"{base['TC_mix_row6E_wt_pct_C3H6_Xp0p75']:.2f} wt % at the page condition. The measured curve of "
    f"part I Fig. 4 lies at {base['R6_fig4_C3H6_measured_X75p0']:.1f} wt % there, so the data rule out the ethane "
    "value in this mixture. The cumulative "
    f"share of the main ethane reaction is {base['TC_eth_share_r1_X0p6']:.3f} at the page "
    f"condition and {base['R4_corners_S1_end_min']:.3f} at least over the stated range up to the cap, "
    "against \"roughly 90% of the total ethane conversion\" (p. 603), with a margin of "
    f"{base['R4_S1_minus_level']:.3f} at the page condition far above its numerical error "
    f"(below 1e-8, V4); without the cap it falls through {SHARE_LEVEL:.2f} in "
    f"{base['R4_corners_n_crossings_uncapped']} of {base['R4_corners_n_corners']} corners. As the share "
    f"of all reaction rates at a point ({base['TC_eth_local_r1_fraction_X0p6']:.2f}) the main reaction meets "
    "\"more than 90% of the total reaction rate\" (p. 602) only up to an ethane conversion of "
    f"{base['R4_X_all_rates_share_level']:.2f}. The mixture fits are not repeated: the two papers "
    "do not print flow rates, equivalent volumes or profiles of those runs, and part I refers to Froment et al. "
    "(Ind. Eng. Chem. Proc. Des. Dev. 15, 495, 1976) for the ethane-propane data, and part II to a paper of "
    "Froment et al. listed as \"to be published\" for the n-butane experiments."))

# %% [markdown]
# ## Validation
#
# - **V1, element balances:** C and H per reaction of ethane model III and part I Table 7
#   (row 4 as read), and along every plug-flow solve.
# - **V2, reaction 1 alone, irreversible:** the closed form $V_e(X)$ against the pymrm
#   outlet conversion, observed order on 250 to 8000 cells with its round-off companion.
# - **V3, reaction 1 alone, reversible:** quadrature $V_e(0.6)$ against the pymrm root, and
#   the pymrm outlet at a long volume against the printed $K_{c1}$.
# - **V4, independent route:** the extrapolated pymrm states against scipy Radau at the
#   same volume (rtol 1e-12, and a second run at 1e-10), and the n-butane-ethane yields of R6 by both routes.
# - **V5, table arithmetic:** two-point lines against `np.polyfit`, $E_{app}$ against a
#   central difference of $\ln(k_1 + k_2)$, the implied 775 °C values against a zero
#   residual sum.
# - **V6:** every independent check value reproduced (above).

# %%
vals2 = base["_v2_vals"]
display(Markdown(
    f"V1: {base['V1_n_reactions_unbalanced']} unbalanced reactions; along the solves the largest "
    f"relative C or H imbalance is below 1e-12 (here "
    f"{max(base['V1_eth_balance_max_rel'], base['V1_mix_balance_max_rel']):.0e}); with Table 7 "
    "row 4 as printed the mixture gains "
    f"{100 * RESULTS['part I Table 7 row 4 as printed (C3H6 -> 3C2H4)']['TC_mix_C_excess_frac']:.2f} % "
    "of its feed carbon. "
    f"V2: closed form $V_e(0.6)$ = {base['TC_eth_r1only_irrev_Ve_X0p6_l']:.5f} l; the "
    "extrapolated pymrm outlet conversion there differs from 0.6 by less than 1e-9 (here "
    f"{base['V2_closed_form_gap']:.0e}); observed orders {base['V2_order_min']:.3f} to "
    f"{base['V2_order_max']:.3f} on {ORDER_NS[0]} to {ORDER_NS[-1]} cells, the finest difference "
    f"{base['V2_finest_difference_over_roundoff']:.1e} times $n\\epsilon|q|$. "
    f"V3: $X_{{eq}}$ = {base['TC_eth_r1only_Xeq']:.5f}; quadrature $V_e(0.6)$ = "
    f"{base['TC_eth_r1only_rev_Ve_X0p6_l']:.5f} l, the pymrm root within 1e-9 relative (here "
    f"{base['V3_pymrm_vs_quadrature_rel']:.0e}); at $V_e$ = 50 l, $Q_1/K_{{c1}} - 1$ is below "
    f"1e-8 (here {base['V3_equilibrium_gap']:.0e}). "
    "V4: the extrapolated pymrm states and Radau agree within 1e-8 relative (here "
    f"{base['V4_pymrm_vs_radau_max_rel']:.0e}); Radau at rtol 1e-10 against 1e-12, within 1e-8 "
    f"(here {base['V4_radau_tolerance_gap_max_rel']:.0e}); the two routes agree on the yields of R6 within 1e-7 "
    f"(here {base['V4_fig5_pymrm_vs_radau_max_rel']:.0e}). "
    "V5: two-point lines and `np.polyfit` agree within 1e-9 kcal/mol (here "
    f"{base['V5_two_point_vs_polyfit_kcal']:.0e}); $E_{{app}}$ and the central difference within "
    f"1e-7 (here {base['V5_Eapp_vs_central_difference_kcal']:.0e}); the residual sums of the "
    f"implied lines are below 1e-12 (here {max(base['V5_k1_implied_residual_sum'], base['V5_k8_implied_residual_sum']):.0e})."))

# %%
# Claims: every number above, with how it is checked.
TAB = 1e-9      # table arithmetic: deterministic, exact up to round-off
PF = 1e-6       # extrapolated plug-flow values (Richardson residue about 1e-12)
for name in [k for k in base if k.startswith("R1_") and k.endswith("_dev_SE")]:
    claims.value(name, base[name], rtol=TAB, atol=1e-9)
claims.exact("R1_n_comparisons", base["R1_n_comparisons"], structural=True,
             note="number of printed estimate-line pairs")
claims.count("R1_n_within_z95_count", base["_abs_dev"], Z95, above=False, min_margin=0.05)
claims.exact("R1_n_two_point_pairs", base["R1_n_two_point_pairs"])
claims.exact("R1_n_testable", base["R1_n_testable"])
claims.count("R1_n_within_z95_testable_count", base["_abs_dev_testable"], Z95, above=False, min_margin=0.05)
claims.value("R1_expected_misses", base["R1_expected_misses"], rtol=TAB)
for c in ("k1", "k2", "k5", "k6", "k8"):
    claims.value(f"R1_eth_{c}_E2pt_kcal", base[f"R1_eth_{c}_E2pt_kcal"], rtol=TAB, unit="kcal/mol")
    claims.value(f"R1_eth_{c}_E2pt_halfunits", base[f"R1_eth_{c}_E2pt_halfunits"], rtol=1e-6)
    claims.value(f"R1_eth_{c}_A2pt", base[f"R1_eth_{c}_A2pt"], rtol=TAB)
    claims.value(f"R1_eth_{c}_A2pt_halfunits", base[f"R1_eth_{c}_A2pt_halfunits"], rtol=1e-6)
for c in ("k1", "k8"):
    claims.value(f"R1_fig2_eth_{c}_775", base[f"R1_fig2_eth_{c}_775"], rtol=TAB)
claims.value("R1_two_point_max_abs_halfunits_k2_k5_k6", base["R1_two_point_max_abs_halfunits_k2_k5_k6"], rtol=1e-6)
for c in ("k1", "k8"):
    for q in ("implied_k775", "implied_k775_over_line", "implied_k775_rel_per_halfunit_E"):
        claims.value(f"R1_eth_{c}_{q}", base[f"R1_eth_{c}_{q}"], rtol=TAB)
for name in ("R2_pro_Eapp_T5weights_kcal", "R2_pro_Eapp_T6_775_kcal", "R2_pro_Eapp_T6_800_kcal",
             "R2_pro_Eapp_T6_825_kcal", "R2_pro_Eapp_T_span_kcal", "R2_pro_Eapp_halfunits",
             "R2_ibu_F", "R2_ibu_Fcrit95_102_103", "R2_ibu_Fcrit95_120_120",
             "R2_ibu_Fcrit_halfunits_vs_print", "R2_ibu_F_halfunits_vs_print", "R2_z95_two_sided",
             "R2_eth_m2_k6_E2pt_kcal", "R2_eth_m2_k6_diff_SE800", "R2_pro_m2_k11_t_minus_z_halfunits",
             "R2_Kc1_vantHoff_dU_kcal", "R2_Kc5_vantHoff_dU_kcal", "R2_Kc2_vantHoff_dU_kcal"):
    claims.value(name, base[name], rtol=1e-6 if "halfunits" in name or "span" in name else TAB)
for lab in ("Kc1", "Kc5"):
    for t in (775, 800, 825):
        claims.value(f"R2_{lab}_partII_over_partI_{t}", base[f"R2_{lab}_partII_over_partI_{t}"], rtol=TAB)
        claims.value(f"R2_{lab}_partII_band_{t}", base[f"R2_{lab}_partII_band_{t}"], rtol=TAB)
claims.count("R2_Kc_n_outside_band_count", base["_Kc_excess"], 1.0, min_margin=0.05)
claims.count("R2_eth_m3_n_t_beyond_z_count", base["_t_eth"], Z95, min_margin=0.05)
claims.count("R2_pro_m1_n_t_beyond_z_count", base["_t_pro"], Z95, min_margin=0.05)
claims.exact("R2_pro_m1_n_t", base["R2_pro_m1_n_t"], structural=True, note="number of printed t values")
claims.count("R2_pro_m1_n_t_beyond_one_sided_count", base["_t_pro"], base["R2_z95_one_sided"], min_margin=0.02)
claims.value("R2_z95_one_sided", base["R2_z95_one_sided"], rtol=TAB)
for name in ("R2_ibu_dof_model_I", "R2_ibu_dof_model_II"):
    claims.exact(name, int(base[name]), structural=True, note="degrees of freedom printed in part II p. 611")
for T in (800, 825):
    claims.value(f"R3_C3H6_pro_below_eth_SE_{T}", base[f"R3_C3H6_pro_below_eth_SE_{T}"], rtol=TAB)
for name in ("R3_C3H6_C2H2_ethane_over_propane_k_800", "R3_factor_2C2H6_row4_Estar",
             "R3_k_C3H6_eth_800", "R3_k_C3H6_pro_800", "R3_factor_T7_row7_Pstar",
             "R3_factor_butene_row11_Pstar", "R3_factor_row12_Bstar", "R3_factor_row12_used", "R3_factor_row13_Bstar",
             "R3_factor_row19_iBstar", "R3_k_factor_800_E65p21_vs_65p20",
             "R3_k_factor_800_E35p50_vs_35p00"):
    claims.value(name, base[name], rtol=TAB)
for name in ("R3_partI_T7_rows", "R3_partI_T7_identical", "R3_partII_T6_rows", "R3_partII_T6_identical",
             "R3_partII_T6_A_differs", "R3_partII_T6_E_differs", "R3_union_ethane_propane_reactions",
             "R3_T7_reactions_in_union", "V1_n_reactions_unbalanced"):
    claims.exact(name, base[name], structural=name.endswith("_rows") or name.startswith("R3_union"),
                 note="number of printed rows or reactions" if name.endswith("_rows") or
                 name.startswith("R3_union") else None)
for name in [k for k in base if (k.startswith("TC_") or k.startswith("R4_") or k.startswith("R5_"))
             and not k.startswith("R4_corners") and k not in ("R4_S1_minus_level", "R4_share_level")]:
    if name != "TC_mix_C_excess_frac":     # a round-off quantity: V1_mix_balance_max_rel
        claims.value(name, base[name], rtol=PF)
for name in ("R4_corners_Xeq_min", "R4_corners_Xeq_max", "R4_corners_S1_end_min", "R4_corners_S1_end_max"):
    claims.value(name, base[name], rtol=1e-6)
for name in [k for k in base if k.startswith("R6_")]:
    claims.value(name, base[name], rtol=PF)
claims.bound("V4_fig5_pymrm_vs_radau_max_rel", base["V4_fig5_pymrm_vs_radau_max_rel"], max=1e-7, basis="tolerance")
claims.count("R4_corners_n_above_level", base["_corners_S1"], SHARE_LEVEL, min_margin=0.01)
claims.exact("R4_corners_n_crossings", base["R4_corners_n_crossings"])
claims.exact("R4_corners_n_corners", base["R4_corners_n_corners"], structural=True,
             note="2 pressures, 3 temperatures, 2 dilutions of the stated runs")
claims.exact("R4_corners_cap_fraction", base["R4_corners_cap_fraction"], structural=True,
             note="window cap, a choice of the sweep")
claims.exact("R4_share_level", base["R4_share_level"], structural=True, note="the paper's level")
claims.exact("R4_corners_n_crossings_uncapped", base["R4_corners_n_crossings_uncapped"])
for name in ("R4_corners_X_cross_min", "R4_corners_X_cross_max"):
    claims.value(name, base[name], rtol=1e-6)
claims.value("R4_S1_minus_level", base["R4_S1_minus_level"], rtol=1e-5)
claims.bound("V1_eth_balance_max_rel", base["V1_eth_balance_max_rel"], max=1e-12, basis="identity")
claims.bound("V1_mix_balance_max_rel", base["V1_mix_balance_max_rel"], max=1e-12, basis="identity")
claims.bound("V2_closed_form_gap", base["V2_closed_form_gap"], max=1e-9, basis="theory",
             note="Richardson over h, h^2, h^3 on 1000 to 8000 cells")
claims.bound("V2_order_min", base["V2_order_min"], min=0.9, max=1.1, basis="theory")
claims.bound("V2_order_max", base["V2_order_max"], min=0.9, max=1.1, basis="theory")
claims.bound("V2_finest_difference_over_roundoff", base["V2_finest_difference_over_roundoff"],
             min=1e3, basis="theory", note="the finest difference far above n eps |q|")
claims.bound("V3_pymrm_vs_quadrature_rel", base["V3_pymrm_vs_quadrature_rel"], max=1e-9, basis="tolerance")
claims.bound("V3_equilibrium_gap", base["V3_equilibrium_gap"], max=1e-8, basis="tolerance")
claims.bound("V4_pymrm_vs_radau_max_rel", base["V4_pymrm_vs_radau_max_rel"], max=1e-8, basis="tolerance")
claims.bound("V4_radau_tolerance_gap_max_rel", base["V4_radau_tolerance_gap_max_rel"], max=1e-8,
             basis="tolerance")
claims.bound("V5_two_point_vs_polyfit_kcal", base["V5_two_point_vs_polyfit_kcal"], max=1e-9, basis="identity")
claims.bound("V5_Eapp_vs_central_difference_kcal", base["V5_Eapp_vs_central_difference_kcal"], max=1e-7,
             basis="tolerance", unit="kcal/mol")
for c in ("k1", "k8"):
    claims.bound(f"V5_{c}_implied_residual_sum", base[f"V5_{c}_implied_residual_sum"], max=1e-12,
                 basis="identity")
claims.exact("V6_check_values_reproduced", len(dev_cv), structural=True,
             note="assert_check_values raises unless every row is within its rtol")

# %%
# The break table: every row's values against the claims they touch
ALIAS = {"R1_n_within_z95_count": "R1_n_within_z95", "R2_Kc_n_outside_band_count": "R2_Kc_n_outside_band",
         "R2_eth_m3_n_t_beyond_z_count": "R2_eth_m3_n_t_beyond_z",
         "R2_pro_m1_n_t_beyond_z_count": "R2_pro_m1_n_t_beyond_z",
         "R2_pro_m1_n_t_beyond_one_sided_count": "R2_pro_m1_n_t_beyond_one_sided",
         "R1_n_within_z95_testable_count": "R1_n_within_z95_testable",
         "R4_corners_n_above_level": "_corners_S1"}
BREAK = []
for label, _, _ in ROWS:
    res = RESULTS[label]
    for name in claims.metrics:
        key = ALIAS.get(name, name)
        if key not in res:
            continue
        v = res[key]
        if name == "R4_corners_n_above_level":
            v = int(np.sum(np.asarray(v) > SHARE_LEVEL))
        if isinstance(v, float) and not np.isfinite(v):
            continue
        BREAK.append((label, name, claims[name], v, claims.breaks(label, name, v)))
bt = pd.DataFrame(BREAK, columns=["injected defect", "claim", "clean", "with defect", "caught"])
caught = bt.groupby("claim").caught.any()
fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)  # noqa: E731
show(bt[bt.caught].groupby("injected defect").head(3), "c28brk", {"clean": fmt, "with defect": fmt})
print(f"{len(ROWS)} rows; claims caught by at least one row: {int(caught.sum())} of {len(caught)}; "
      f"not caught: {sorted(caught[~caught].index) or 'none'}")

# %% [markdown]
# ## What pymrm adds
#
# R1 to R3 are table arithmetic and need no solver: pymrm contributes nothing there. For
# R4 to R6 and V2 to V4 pymrm provides the plug flow in the equivalent reactor volume as a
# reusable steady model (constant upwind operators assembled once, a `NumJac` block per
# cell, one `newton` solve per volume, outlet values by `compute_boundary_values`), and
# `pymrm.checks` for the roots (the volume at a conversion, the 0.90 crossings) and the
# observed order. The same balances integrate with scipy Radau, the page's independent
# route, which agrees with the extrapolated pymrm values. With it, and with scipy for the sweeps over conditions, the page computes
# what the papers do not print: the cumulative share of the main ethane reaction along
# the conversion over the stated range of conditions, the effect on the mixture yields
# of the choice between two single-feed constants that are two orders of magnitude apart, and
# the ethylene yield that part II Table 6 gives with row 12 as printed.

# %% [markdown]
# ## Reuse

# %%
T6_UNBALANCED = {     # rows of part II Table 6 that `element_imbalance()` flags, all four columns
    str(no): reaction
    for col in ("nB_iB", "nB_E", "nB_P", "nB_E_P")
    for no, reaction, bad in zip(
        mix[(mix.part == "II") & mix[col].str.startswith("x", na=False)].no,
        mix[(mix.part == "II") & mix[col].str.startswith("x", na=False)].reaction,
        np.abs(table6_scheme(DEFAULTS, col, TC["t_c"]).element_imbalance()).max(axis=1) > 1e-9)
    if bad}
T6_BAD_ROWS = sorted(T6_UNBALANCED, key=int)
T6_BAD_TEXT = (", ".join(T6_BAD_ROWS[:-1]) + " and " + T6_BAD_ROWS[-1] if len(T6_BAD_ROWS) > 1
               else T6_BAD_ROWS[0])
T6_BAD_REACTIONS = ", ".join(T6_UNBALANCED[n] for n in T6_BAD_ROWS)

# %%
display(Markdown(
    rf"""
- **Constants:** take $A$ and $E$ from the CSVs, with $T = t + 273.15$ K and $E$ in
  kcal/mol; daggered constants are l/(mol s). Part I Table 7 row 4 is 2C3H6 → 3C2H4.
  In part II Table 6 row 12 use $7.0\times10^{{12}}$, not the printed $7.0\times10^{{13}}$ (R6).
- **Mixture schemes:** the superposed constants are the single-feed ones except the rows
  listed in R3; the propane scheme's trial-and-error C3H6 ⇌ C2H2 + CH4 is the one the mixtures use.
  Do not take the ethane fit's constant of that reaction into a mixture scheme. The page tests it
  at 50 and 75 wt % ethane: at 75 wt % it gives {base['R6_fig5_C3H6_row2_ethane']:.1f} wt % propylene where
  {base['R6_fig5_C3H6_measured']:.1f} was measured, at {X_B} % n-butane conversion (R6). For ethane alone use part I Table 3 as a whole: there the
  ethane value is the authors' own fit. For ethane with propane
  use part I Table 7. For the other mixtures take the rows that part II Table 6 marks. Both tables are in
  `sundaram-1977-mixture-schemes.csv`; its last four columns hold the marks of Table 6. Column A of that file
  holds the printed main values. In all mixtures of Table 6 put $7.0\times10^{{12}}$ in row 12. Two binary
  mixtures need one more change (footnotes of Table 6, p. 615): $3.85\times10^{{11}}$ in row 4 for n-butane with
  ethane, and $5.553\times10^{{14}}$ in row 11 for n-butane with propane. The ternary mixture and n-butane with
  iso-butane need no other change.
- **Reactor:** `PlugFlow` takes any `Feed` and any `Scheme` with the rate forms of these tables;
  write a second-order step of one species as `C2H4 + C2H4 -> C4H8`. Give `Scheme` the $K_c$ of the
  temperature you set in `Feed` (`Kc_forms` in this notebook, not in `model.py`): the two are not compared, and a mismatch shifts the
  equilibrium without a message. When `solve` stops with an error, call it first at a thousandth of your volume
  and then double the volume up to yours.
  Check `element_imbalance()` first: part II Table 6 rows {T6_BAD_TEXT} ({T6_BAD_REACTIONS}) do not
  balance as printed, and they make the yield of C6+ too large. For a tube with a heat balance see
  `C2.10`, for parity against measured runs `C2.1`.
- **Related pages:** `C2.1` (Xu and Froment, kinetics from printed tables in an integral
  reactor), `C2.10` (o-xylene oxidation in a non-isothermal tube), `C2.13` (Voltz kinetics).
"""))

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

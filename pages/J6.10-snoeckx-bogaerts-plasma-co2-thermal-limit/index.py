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
# title: "Snoeckx and Bogaerts (2017): the thermal limit on the plasma CO2 plot is for gas that is all heated"
# description: "The thermal equilibrium limit that reviews draw in the efficiency against conversion plot of plasma CO2 splitting holds for gas heated all to one temperature. The page recomputes it, gives the limit when only a share of the gas is heated, and follows what is lost when the heat spreads."
# categories: [sec:J, struct:S6, struct:S10, tier:T2, data:tier2]
# date: 2026-12-24
# ---
#
# # Snoeckx and Bogaerts (2017): the thermal limit on the plasma CO2 plot is for gas that is all heated
#
# **Catalog ID:** `J6.10` · **Structures:** `S6`, `S10` · **Tier:** T2
#
# Plots of energy efficiency against conversion for plasma splitting of CO2 carry a "thermal equilibrium limit".
# **The limit in the review of Snoeckx and Bogaerts (2017) is that of gas heated all to one temperature; if only a share
# of the gas is heated, evenly, and is cooled without loss of CO, the same equilibrium at 1 atm allows 48 % at most, at a
# conversion of 70 % of that share.** The review says that a gliding arc processes about 20 % of the gas: with all of that
# share at 3060 K and its CO kept, equilibrium gives a conversion of 10 % at 45 %, where the line stands at 19 %; if the gas
# stays in equilibrium while its heat spreads, the same arc falls to 23 % once the heat has spread over about a third of
# the arc's radius. So a point above the line does not by itself show non-equilibrium, and a point higher than 48 % needs
# something beyond this limit: non-equilibrium, O atoms that react with CO2 on cooling, or recovered heat. Van den Bekerom
# et al. (2019) made this argument for microwave plasmas and Vermeiren and Bogaerts (2020) stated it for gliding arcs in
# words; this page puts numbers on it in the review's own plot.
#
# **The terms.** *Conversion* is the part of all the CO2 fed that has become CO. *Energy efficiency* is the reaction
# enthalpy stored in that CO, divided by the electrical energy put in. The *specific energy input* (SEI) is that energy per
# mole or per molecule of all the CO2 fed. A *gliding arc* is a thin electric arc that a gas stream blows along two
# electrodes; much of the gas passes beside it. *Quenching* is cooling the hot gas so fast that the CO in it does not burn
# back to CO2. *Non-equilibrium* here means that the plasma splits CO2 in another way than by heating the gas, for example
# through molecules that vibrate more strongly than the gas temperature implies.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J6.10-snoeckx-bogaerts-plasma-co2-thermal-limit"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, NumJac, newton, checks.observed_orders, checks.find_roots.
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
    """Prose whose numbers are written by code (``<<name:format>>``), so they cannot drift."""
    def fill(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", fill, text)))


# %% [markdown]
# ## Background
#
# Plasma reactors can split CO2 into CO and oxygen with electricity. The review of Snoeckx and Bogaerts collects the
# results of many reactors in one plot, its Fig. 24 (p. 5834): energy efficiency against conversion, one marker per
# experiment. It draws a dashed line, the "Thermal equilibrium limit", into the plot, and reads the markers of the gliding
# arcs against it: "almost all of the results obtained are far above the thermal equilibrium limit", and "This demonstrates
# the non-equilibrium character of this type of plasma, even at atmospheric pressure" (p. 5833). It uses the same comparison
# for the dry reforming of methane (p. 5845).
#
# The review has more support for that reading than the plot. It cites models of gliding arcs in which vibrating CO2 is split by electrons
# (p. 5832). It also has a second benchmark, the maximum of the line, which it quotes as "~45-50%" (p. 5826) and which it uses for microwave
# plasmas (p. 5831). For microwave plasmas it concludes on non-equilibrium up to 40 % conversion because the results cross
# its target of 60 %, and calls results at 40 to 90 % conversion most probably thermal (p. 5834).
#
# This page asks one question: what does the line itself allow a reader to conclude? The line takes no account of gas that
# passes beside the arc, while the same review explains the low conversion of gliding arcs by exactly that gas (pp. 5831,
# 5833, 5834).

# %% [markdown]
# ## The published model
#
# **The definitions (Eqs. 3, 6 and 7, p. 5825).** With conversion $X$, standard reaction enthalpy 283 kJ/mol and
# specific energy input SEI per mole of CO2 fed,
#
# $$\eta = \frac{X\,\Delta H^\circ}{\mathrm{SEI}}, \qquad \text{energy cost} = \frac{\mathrm{SEI}}{X}.$$
#
# **The limit (Fig. 2 and text, p. 5808).** The review heats 1 mole of CO2 from 300 K to a temperature $T$, lets it reach
# equilibrium there, and divides. It prints the result at four temperatures and as two curves. It does not print the
# pressure, the list of species or the thermodynamic data (the text of all 60 pages was searched for them), nor what happens to the CO on
# cooling. This page writes the calculation as van den Bekerom et al. do (Eqs. 12 and 13, p. 10), for CO2, CO, O2 and O:
#
# $$\mathrm{SEI}(T) = X h_{CO} + (1-X) h_{CO_2} + n_{O_2} h_{O_2} + n_{O} h_{O} - h_{CO_2}(300\,\mathrm{K}),$$
#
# with all $h$ at $T$ and including the enthalpy of formation, and $n$ in mole per mole of CO2 fed. Counting all CO that the hot gas holds
# is their "ideal quenching" (p. 10).
#
# **One unknown per temperature.** With $y = \sqrt{p_{O_2}/1\,\mathrm{bar}}$ the two equilibria give
# $p_{CO_2} = p_{CO}\,y/K_1$ and $p_O = K_2 y$, the oxygen balance gives $p_{CO} = 2y^2 + K_2 y$, and the sum of the
# partial pressures fixes $y$.
#
# **Gas that is heated in part (van den Bekerom et al., Eqs. 14 and 15, pp. 11 and 12).** A share $f$ of the gas is at $T$
# and the rest stays cold. Then $X = f X_{loc}$ and $\mathrm{SEI} = f\,\mathrm{SEI}_{loc}$, so the efficiency is that of the
# hot share alone. The low conversion of the mixture says nothing about it.
#
# **Any distribution of heat (this page's step from there).** On one temperature, $X \le \eta^* \,\mathrm{SEI}/\Delta H^\circ$,
# where $\eta^*$ is the largest value of $\eta(T)$, the *ceiling*. A sum over gas parcels at different temperatures keeps this
# inequality, so no distribution of heat gets above $\eta^*$, as long as every parcel is at its own equilibrium and its CO is kept. A single share $f = X/X^*$ at the best
# temperature reaches the ceiling at every conversion up to $X^*$. Above $X^*$ the uniform line is the limit. Once the
# definition of $\eta$ is given, this is an identity, not a test.
#
# **Heat that spreads (CHOSEN by this page, in neither paper).** Gas flows as a plug through a tube. At time zero a core of
# radius $r_c$ that holds the share $f$ of the flow is at one temperature and the rest at 300 K. The heat spreads by diffusion and the gas
# stays at equilibrium everywhere, so CO burns back where the gas cools. With one diffusivity $D$ for heat and for all
# species, the total enthalpy $H$ per mole of CO2 follows
#
# $$\frac{\partial H}{\partial Z} = \frac{1}{\xi}\frac{\partial}{\partial \xi}\left(\xi\,\frac{\partial H}{\partial \xi}\right),
#   \qquad \xi = r/R,\quad Z = D t/R^2,\quad \tau = D t/r_c^2 = Z/f,$$
#
# with zero flux at the axis and at the wall, and two algebraic equations per ring: $H = H(T, y)$ and the sum of the
# partial pressures. At $\tau = 0$ the efficiency is that of the hot share; for large $\tau$ all gas has one temperature
# and the efficiency lies on the uniform line. If instead the composition froze at once, the efficiency would keep its first value.
#
# | symbol | meaning | in `model.py` |
# |---|---|---|
# | $X$, $n_{O_2}$, $n_O$ | CO, O2 and O per CO2 fed | `State.X`, `State.O2`, `State.O` |
# | $\mathrm{SEI}$, $H$ | enthalpy above the feed, kJ per mol CO2 | `State.H` |
# | $\eta$, $\eta^*$, $X^*$, $T^*$ | efficiency; its largest value, there the conversion and temperature | `State.eta`, `Gas.best()` |
# | $f$ | heated share of the gas flow | `Config.share` |
# | $\tau$ | spreading $D t/r_c^2$ | `TAUS` |

# %% [markdown]
# ## Parameters and assumptions
#
# | quantity | value | source |
# |---|---|---|
# | feed temperature | 300 K | review, p. 5808 |
# | reaction enthalpy in $\eta$ | 283 kJ/mol | review, pp. 5808 and 5825 |
# | heated share of a gliding arc | 20 % (two-dimensional arc), 40 % (arc in a vortex tube) | review, p. 5831 |
# | efficiency target | 60 % | review, p. 5826 |
# | pressure | 1 atm | CHOSEN; inside the window that the printed conversions leave (R1) |
# | species | CO2, CO, O2, O, ideal gases | CHOSEN; without O atoms the printed values are missed (R1) |
# | highest temperature | 5000 K | CHOSEN; the end of the axis of the review's Fig. 2 |
# | spreading model | plug flow, one $D$, sharp core, constant density, local equilibrium, heating before spreading | CHOSEN |
#
# **The two shares.** The review writes "e.g. about 20% depending on the actual geometry" for the two-dimensional arc and rests the
# 40 % on a private communication (its reference 158). In the model of Sun et al. (2017), one of the review's sources, 20 %
# is an assumed input (PDF p. 9), next to a range of 10 to 20 % from other work. Neither is a measured share of *heated* gas.
#
# No heat is recovered: the energy in the hot products counts as lost. The thresholds in the claims table were set with the planning
# values of this page known, so they guard the numbers; they are not blind tests.

# %%
C = M.Config()                      # 1 atm, 20 % heated, example point 10 % conversion at 45 % efficiency

# %% [markdown]
# ## The data
#
# - **Printed values** of the review (p. 5808), typed in `model.PRINTED`.
# - **Thermodynamic data, first set:** the seven-coefficient fits of NASA TM-4513, copied by script from the data file of
#   Cantera; the report itself was not read.
# - **Second set:** the NIST-JANAF Shomate rows of page `D3.8` for CO2, CO and O2, with a nine-coefficient NASA fit for O.
#   What `D3.8` says about these rows: the temperature ranges meet with small enthalpy steps, and it recommends carrying
#   enthalpy instead of temperature in a balance. It also uses the JANAF tables as a band around the Shomate rows. The steps of the
#   three species used here are printed below.
# - **DIGITISED figures** of the review: the curves of Fig. 2, the dashed line of Fig. 24, the eleven gliding-arc
#   markers of Fig. 22c above 44 % efficiency, and one more marker of Fig. 22c near the example of the opening. They support the text; the numbers of the opening do not rest on them.
# - **Check values** computed by another script without this page's code.

# %%
FILES = {"nasa": "nasa-tm4513-gas.csv", "oxygen9": "nasa-tp2002-211556-atomic-oxygen.csv",
         "fig2": "snoeckx-2017-fig2-curves.csv", "fig24": "snoeckx-2017-fig24-line.csv",
         "markers": "snoeckx-2017-ga-markers-above-44.csv", "near": "snoeckx-2017-ga-kim-marker.csv"}
D38 = "D3.8-degroote-froment-cpox-adiabatic-reformer"
DATA = {k: load_data(f, page=PAGE) for k, f in FILES.items()}
DATA["shomate"] = load_data("nist-webbook-shomate.csv", page=D38)
for f, page in [(f, PAGE) for f in FILES.values()] + [("nist-webbook-shomate.csv", D38)]:
    print(cite_data(load_meta(f, page=page)).replace(chr(8212), ";"))

S = M.Studies(DATA)
second = S.second_gas().thermo
print("enthalpy steps of the Shomate rows where two ranges meet (J/mol):")
for name in ("CO2", "CO", "O2"):
    joins = DATA["shomate"][DATA["shomate"].species == name].T_max_K.to_numpy(float)[:-1]
    print(f"  {name:3s}", ", ".join(f"{1e3 * float(second.h(name, T + 1e-9) - second.h(name, T)):+.1f} at {T:.0f} K" for T in joins))

# %% [markdown]
# ## PyMRM implementation
#
# The limit needs one root per temperature. `Gas.state` finds it with a few lines of NumPy; no transport operator is
# involved. The largest efficiency comes from a scan and the root of a central difference, and crossings from `checks.find_roots`.
#
# `HotCore` is the pymrm model. Each ring has three unknowns, scaled to order one: $H/H^*$, $T/T^*$ and $\ln(y)/10$.
#
# - `construct_grad` with `{"a": 1, "b": 0, "d": 0}` at both ends states $\partial H/\partial n = 0$ at the axis and at the
#   wall. `construct_div` with `nu=1` is the cylindrical divergence. Both are assembled once.
# - `NumJac((n, 3))` differentiates the two algebraic rows, which couple the unknowns of one ring only. The linear transport row
#   enters with its exact matrix, and `newton` solves the $3n$ equations together.
# - Half of the rings lie in the core, so that the initial step falls on a face. Time steps are equal in $\sqrt\tau$ between
#   read-outs, with a two-stage implicit scheme of second order.
# - For a diffusivity that depends on temperature the face value is the harmonic mean, because neighbouring rings are
#   resistances in series.
#
# Because $D$ is one constant, $H$ also has a Bessel series. `BesselRoute` uses it as the independent check; with
# $D(T)$ there is no such series.

# %%
core = M.HotCore(S.gas(), C.share, 20, ratio=0.8)
core._step(0.002)                   # a state in which every term is active
known = core.u[:, 0].copy()


def one_stage(u):
    """Residual and Jacobian of one implicit stage of 0.001 from the state above."""
    matrix = core.unit - 0.001 * core._spread(u)
    res, jac = core.numjac(core._local, u)
    res = res.reshape(core.shape).copy()
    res[:, 0] += matrix @ u[:, 0] - known
    return res, jac + core.first @ matrix @ core.first.T


test = check_jacobian(one_stage, core.u.copy(), rtol=1e-2)
assert test["ok"], test
print(f"check_jacobian: relative mismatch below 1e-2 (here {test['max_rel_error']:.1e})")

_t = time.time()
CHECK = assert_check_values(M.check_table(S, C), page=PAGE)
TIMES["check table"] = time.time() - _t

# %%
_t = time.time()
NAMES = ("printed", "limits", "example", "markers", "marker", "arc", "base", "cores", "variable", "crossings", "estimate", "opening")
B = M.run_studies(S, C, NAMES)
TIMES["results"] = time.time() - _t
G = S.gas()

# %% [markdown]
# ## Results
#
# ### R1. The printed limit is that of gas at one temperature, at about 1 atm, with O atoms

# %%
print("review, p. 5808, against the calculation at 1 atm (in %)")
print(f"{'quantity':<12}{'T (K)':>6}{'printed':>9}{'page':>8}{'distance in units of the last printed digit':>46}")
for name, T, value, unit, calc, dist in B["rows"]:
    print(f"{'conversion' if name == 'X' else 'efficiency':<12}{T:>6}{value:>9g}{calc:>8.2f}{dist:>46.2f}")
say("Each of the eight printed percentages lies within one unit of its last digit (largest distance <<u:.2f>>), and <<n:d>> of 8 are the "
    "rounded value itself. The exceptions are the efficiencies at 2000 K (<<e2:.2f>> %, printed 4.4) and at 5000 K (<<e:.2f>> %, printed "
    "\"only 35%\"). The energy cost at 3500 K is <<c:.0f>> kJ/mol against the printed ~602 (<<g:.2f>> % apart). The 1.2 % at "
    "1954 K and the 45 to 80 % at 3000 to 3500 K are values that the review takes from other work.",
    u=B["c1_max_units"], n=B["c1_rounds"], e2=[r[4] for r in B["rows"] if r[:2] == ("eta", 2000)][0], e=[r[4] for r in B["rows"] if r[:2] == ("eta", 5000)][0], c=B["c2_cost"], g=100 * B["c2_cost_gap"])
say("**Pressure.** The review does not print it. Its conversions at 2000 and 3500 K, with half a unit of the last digit, both hold for "
    "<<lo:.3f>> to <<hi:.3f>> atm. That window contains 1 atm. Without O atoms the two windows do not meet: the gap is <<gap:.2f>> atm. "
    "So O atoms are inferred to be in the review's calculation; its text does not say so.",
    lo=B["c3_lo"], hi=B["c3_hi"], gap=-M.run_studies(S, replace(C, atoms=1e-30), ("printed",))["c3_width"])

# %%
READINGS = [("1 atm, CO2, CO, O2, O (page)", C), ("1 bar", replace(C, p_atm=1 / M.P_ATM)), ("0.5 atm", replace(C, p_atm=0.5)),
            ("2 atm", replace(C, p_atm=2.0)), ("no O atoms", replace(C, atoms=1e-30)), ("recipe of the text", replace(C, recipe=True))]
print(f"{'reading':<32}{'largest gap':>12}{'cost 3500 K':>13}{'X at 3000 K':>13}{'Fig. 2 X':>10}{'Fig. 2 eta':>11}{'Fig. 24':>9}")
print(f"{'':<32}{'(points)':>12}{'(kJ/mol)':>13}{'(%)':>13}{'(rms)':>10}{'(rms)':>11}{'(rms)':>9}")
READ = {}
for label, cfg in READINGS:
    q = READ[label] = S.printed(cfg)
    print(f"{label:<32}{q['c1_max_points']:>12.2f}{q['c2_cost']:>13.0f}{100 * q['X3000']:>13.1f}" + (
        f"{'as page':>30}" if cfg.recipe else f"{q['fig2_rms_X']:>10.2f}{q['fig2_rms_eta']:>11.2f}{q['fig24_rms']:>9.2f}"))
q = G.state(3500.0)
print(f"if every O atom also made a CO on cooling: {100 * M.DH * float(q.yield_super / q.H):.1f} % at 3500 K (printed 47)")

# %%
_max2 = DATA["fig2"][DATA["fig2"].curve == "efficiency"].value_pct.max()
_max24 = DATA["fig24"].efficiency_pct.max()
say("**Where the figures differ (DIGITISED).** The efficiency drawn in the review peaks at <<a:.1f>> % in Fig. 2 and at <<b:.1f>> % in "
    "Fig. 24; the page's calculation peaks at <<c:.1f>> %. That is more than the reading error of about 0.1 points. The line "
    "of Fig. 24 taken alone therefore lies closer to the calculation at 2 atm (rms <<d:.2f>> against <<e:.2f>> points), but the "
    "conversions that the review prints for 2000 and 3500 K exclude 2 atm (at 3500 K it would be <<f:.0f>> %, printed 80). The cause of the lower peak is not established. Read with the review's own "
    "peak, the ceiling of the opening is 47 instead of 48 %.",
    a=_max2, b=_max24, c=B["c4_eta"], d=READ["2 atm"]["fig24_rms"], e=B["fig24_rms"], f=100 * float(S.gas(2.0).state(3500.0).X))
RECIPE = {T: h / X + dh for T, (h, X, dh) in M.RECIPE.items()}
say("**Numbers in the text that do not fit each other (p. 5808).** The text adds the heat per mole converted and the reaction enthalpy. "
    "At 2000 K its inputs (92 kJ/mol, 1.5 %, 245 kJ/mol) give <<a:.1f>> MJ/mol, not the printed ~7.9, while the printed 4.4 % does "
    "follow from them (<<b:.2f>> %). At 3500 K (184, 80 %, 206) they give <<c:.0f>> kJ/mol, not ~602, but 283/602 is the printed 47 %. The reaction enthalpies 245 and 206 "
    "are <<d:.0f>> and <<e:.0f>> kJ/mol in the page's data. With the conversion that the review prints for 1954 K, 1.2 %, the sum for 2000 K "
    "would be <<f:.1f>> MJ/mol. The origin of these numbers is not established, and nothing on this page rests on them.",
    a=RECIPE[2000] / 1e3, b=100 * M.DH / RECIPE[2000], c=RECIPE[3500], f=(92 / 0.012 + 245) / 1e3,
    **{k: float(G.thermo.h("CO", T) + G.thermo.h("O2", T) / 2 - G.thermo.h("CO2", T)) for k, T in (("d", 2000.0), ("e", 3500.0))})

# %% [markdown]
# ### R2. The same equilibrium with a share of the gas heated
#
# The next figure is the plane of the review's Fig. 24. Only the heated share differs between the lines: pressure, data,
# quench and definition of the efficiency are the same. Of the review's gliding-arc markers only those above the ceiling
# and the one nearest to the example of the opening are drawn; the others lie below the ceiling.

# %%
arc, base = B["arc"], B["base"]
T = np.linspace(1500.0, 5000.0, 701)
line = G.state(T)
fig, ax = plt.subplots(figsize=(8.6, 5.4))
ax.add_patch(plt.Rectangle((0, 40), 15, 10, color="0.88", zorder=0,
                           label="gliding arcs as printed on p. 5831 (best efficiency 40 to 50 %, conversion below 15 %)"))
ax.plot(100 * line.X, 100 * line.eta, "k-", lw=2, label="all gas at one temperature (the review's limit)")
ax.plot(DATA["fig24"].conversion_pct, DATA["fig24"].efficiency_pct, "x", ms=4, color="0.45", label="limit line of Fig. 24, DIGITISED")
for f, c in ((0.4, "C2"), (0.2, "C0")):
    ax.plot(100 * f * line.X, 100 * line.eta, "-", color=c, label=f"{100 * f:.0f} % of the gas at one temperature, the rest cold")
ax.axhline(B["c4_eta"], color="C3", ls="--", lw=1.8)
ax.text(99, B["c4_eta"] + 0.8, f"ceiling: {B['c4_eta']:.0f} % for any share heated", color="C3", ha="right")
k = [i for i, t in enumerate(M.TAUS) if t <= 1]
ax.plot(100 * np.r_[C.point[0], arc["X"][k]], np.r_[B["c6_share_line"], 100 * arc["eta"][k]], "o-", color="C1", ms=5,
        label="the same arc while its heat spreads ($\\tau$ = 0 to 1)")
for t in (0.01, 0.1, 0.3):
    i = M.TAUS.index(t)
    ax.annotate(f"$\\tau$ = {t:g}", (100 * arc["X"][i], 100 * arc["eta"][i]), xytext=(7, -11), textcoords="offset points", color="C1", fontsize=8)
hot = DATA["markers"][DATA["markers"].efficiency_pct > B["c4_eta"]]
for (name, d), m in zip(hot.groupby("series"), ("<", ">")):
    ax.plot(d.conversion_pct, d.efficiency_pct, m, color="C4", mfc="C4" if "Calc" not in name else "none", ms=7,
            label=f"{name}, {'calculated' if 'Calc' in name else 'measured'}, DIGITISED")
ax.plot(DATA["near"].conversion_pct, DATA["near"].efficiency_pct, "<", color="C4", mfc="w", ms=7, label="Kim [160], marker nearest to the example, DIGITISED")
ax.set(xlabel="conversion of all the CO2 fed, %", ylabel="energy efficiency, %", xlim=(0, 100), ylim=(0, 70),
       title="Heating a share of the gas lifts the thermal limit at low conversion")
ax.legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
plt.show()

# %%
say("**The temperature it needs.** With 20 % of the gas heated, 10 % conversion means that half of the CO2 in the hot share is split. "
    "That needs <<T:.0f>> K in the whole share and gives <<e:.1f>> % (<<s:.2f>> eV per molecule of all the gas). The line for gas that is all "
    "heated gives <<l:.1f>> % at the same conversion. The gliding-arc models read for this page are cooler. The review quotes models with an arc at "
    "1200 K (p. 5832); equilibrium there converts <<x1:.4f>> % of the hot gas. Wang et al. (2017) compute at most about 2700 K in the centre of the arc "
    "(manuscript pp. 12 and 14) and 2400 K as a time average (p. 7); equilibrium there converts <<x3:.0f>> and <<x2:.0f>> % of the hot gas, at <<e3:.0f>> and <<e2:.0f>> % "
    "efficiency.", T=B["c6_T"], e=B["c6_share_line"], s=C.share * float(G.state(B["c6_T"]).H) / M.EV, l=B["c6_line"],
    x1=B["x_X_1200"], x2=B["x_X_2400"], x3=B["x_X_2700"], e2=B["x_eta_2400"], e3=B["x_eta_2700"])
say("So the example shows what the line does not exclude. It does not show that a gliding arc is that hot. The review's conclusion has support outside the plot, and so has "
    "the same conclusion of Wang et al., who also draw a thermal limit (their Fig. 3, manuscript p. 9) and write that their arc \"clearly operates in non-equilibrium conditions\" "
    "(p. 10): their model has a local conversion of 80 % (p. 13) in an arc of at most about 2700 K, against <<x:.0f>> % at equilibrium.", x=B["x_X_2700"])
say("**Which share fits a point.** The point (10 %, 45 %) is within equilibrium for a heated share from <<a:.3f>> to <<b:.3f>>. The review's 20 % lies inside, but only "
    "<<m:.3f>> from the upper end: with 20 % heated evenly the efficiency at this conversion is <<e:.1f>> %.",
    a=B["c16_lo"], b=B["c16_hi"], m=B["c16_margin"], e=B["c6_share_line"])
say("**Markers (DIGITISED).** The example is an illustration, not a measured point. The gliding-arc marker of Fig. 22c nearest to it is one of "
    "Kim et al., at (<<x:.1f>> %, <<y:.1f>> %). The line gives <<l:.1f>> % there and 20 % heated gas <<s:.1f>> %; shares from <<a:.2f>> to <<b:.2f>> are within equilibrium. "
    "<<n:d>> markers stand above the ceiling: <<k:d>> of Kim et al. and <<c:d>> of the series \"Sun (Calc.)\", which is calculated although the "
    "caption of Fig. 22 says experimental. The highest marker below the ceiling is at <<h:.1f>> % and the lowest above it at <<g:.1f>> %, so the count is the same for any "
    "ceiling between them. For these ten, equilibrium with ideal quench at 1 atm and without recovered heat is not enough. The page does not decide what else is at work.",
    x=B["near_X"], y=B["near_eta"], l=B["c17_line"], s=B["c17_share"], a=B["c17_lo"], b=B["c17_hi"], n=B["c8_count"],
    k=B["c8_kim"], c=B["c8_sun"], h=B["highest_below"], g=B["lowest_above"])
_p20, _p40 = 20 * B["c4_X"] / 100, 40 * B["c4_X"] / 100
say("**The two shares of the review.** With 20 % heated the ceiling is reached at <<a:.1f>> % conversion, with 40 % at <<b:.1f>> %. Beyond that the "
    "efficiency falls, to <<c:.1f>> % at 5000 K, where nearly all CO2 of the hot share is split.", a=_p20, b=_p40, c=100 * float(G.state(5000.0).eta))

# %% [markdown]
# ### R3. What moves the ceiling

# %%
print("pressure (atm)   ceiling (%)   local conversion there (%)   T (K)")
for p in (0.05, 0.15, 1.0, 10.0):
    q = S.gas(p).best()
    print(f"{p:14g}{100 * float(q.eta):14.1f}{100 * float(q.X):29.1f}{float(q.T):8.0f}")
print("super-ideal quench: every O atom takes an oxygen atom from CO2 that is left")
for p in (0.05, 1.0, 10.0):
    q, eta = S.gas(p).super_ideal()
    print(f"{p:14g}{100 * eta:14.1f}{'':>29}{float(q.T):8.0f}")
say("**Pressure.** The ceiling falls from <<a:.1f>> % at 0.05 atm to <<b:.1f>> % at 10 atm and passes 45 % at <<c:.1f>> atm. "
    "The second set of thermodynamic data gives <<d:.2f>> % at 1 atm instead of <<e:.2f>>.",
    a=B["c9_low"], b=B["c9_high"], c=B["c9_atm_45"], d=B["c5_second_set"], e=B["c4_eta"])
say("**O atoms on cooling.** Van den Bekerom et al. call it super-ideal quenching when O atoms react with CO2 to more CO (p. 12). If every O atom did so, "
    "the best efficiency at 1 atm would be <<a:.1f>> %, above the review's target of 60 % up to <<p:.1f>> atm. <<n:d>> of the ten markers above the ceiling are higher "
    "still. Wolf et al. (2020, p. 9) quote about 50 % for thermal conversion and over 70 % with super-ideal quenching from other work and give no pressure in that passage. "
    "The kinetic model of Vermeiren and Bogaerts (2020, manuscript p. 33) prints 59 % for purely thermal conversion quenched at 100 mbar; the page's ideal quench gives at most <<v:.1f>> % at "
    "that pressure, and the difference was not examined. At the other end, if all CO burns back on slow cooling, the efficiency is zero.",
    a=B["c10_super"], p=B["c10_atm_60"], n=B["c8_super"], v=100 * float(M.Gas(S.nasa, 0.1).best().eta))

# %% [markdown]
# ### R4. What is lost when the heat spreads (pymrm, CHOSEN model)

# %%
CASES = (0.0,) + M.TAUS[:6]
print("the arc of the opening, 20 % of the gas at first at one temperature, gas at equilibrium everywhere")
print("tau = D t/rc^2      " + "".join(f"{t:>8g}" for t in CASES))
X_arc = 100 * np.r_[C.point[0], arc["X"][:6]]
rows = [("efficiency, %", np.r_[B["c6_share_line"], 100 * arc["eta"][:6]]), ("conversion, %", X_arc),
        ("uniform line there, %", [100 * float(G.state(M.one_root(lambda t: float(G.state(t).X) - x / 100, 900.0, 5950.0)).eta) for x in X_arc])]
for label, v in rows:
    print(f"{label:<22}" + "".join(f"{x:>8.2f}" for x in v))
print("more energy in the core, so that the conversion stays 10 %")
print(f"{'efficiency, %':<22}" + "".join(f"{x:>8.1f}" for x in B["keep_eta"]))
print(f"{'core temperature, K':<22}" + "".join(f"{x:>8.0f}" for x in B["keep_T"]))
print("best core for each tau, up to 5000 K")
for label, key in (("even core, %", "step"), ("parabolic core, %", "bowl")):
    print(f"{label:<22}" + "".join(f"{100 * v:>8.1f}" for _, v in B[key]))
    print(f"{'  enthalpy over H*':<22}" + "".join(f"{r:>8.2f}" for r, _ in B[key]))
print("core at the ceiling temperature")
print(f"{'D constant, %':<22}{B['c4_eta']:>8.1f}" + "".join(f"{x:>8.1f}" for x in 100 * base["eta"][:6]))
print(f"{'D as T^0.7, %':<22}{B['c4_eta']:>8.1f}" + "".join(f"{x:>8.1f}" for x in B["expo_eta"][:6]))
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].axhline(B["c6_share_line"], color="C0", ls="--", label="composition frozen at once")
ax[0].semilogx(M.TAUS, 100 * arc["eta"], "o-", color="C1", label="pymrm, gas stays at equilibrium")
ax[0].semilogx(M.TAUS, 100 * arc["exact"], "k+", ms=9, label="Bessel series")
ax[0].semilogx(M.TAUS, [arc["far_eta"]] * 7, "k:", label="all gas at one temperature, same energy")
ax[0].set(xlabel="spreading $\\tau = D\\,t/r_c^2$", ylabel="energy efficiency, %", title="Spreading at equilibrium loses the gain", ylim=(-1, 50))
ax[0].legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.08))
for t, c in ((0.003, "C0"), (0.03, "C2"), (0.1, "C1"), (0.3, "C3")):
    h = M.HotCore(G, C.share, 100, S.core_ratio(C))
    h.march(10, tuple(x for x in M.TAUS if x <= t))
    ax[1].plot(h.r_c / np.sqrt(C.share), 100 * h.conversion(), color=c, label=f"$\\tau$ = {t:g}")
ax[1].set(xlabel="radius over core radius", ylabel="local conversion, %", title="CO burns back at the edge of the core")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**The same arc.** Its efficiency falls from <<a:.1f>> to <<b:.1f>> % at $\\tau$ = 0.01 and to <<c:.1f>> % at $\\tau$ = 0.1. The length $\\sqrt{D t}$ is then "
    "<<r:.2f>> of the core radius, the \"about a third\" of the opening. At $\\tau$ = 1 almost nothing is left (<<d:.2f>> %). In the end all gas is at one temperature and the efficiency is on the uniform "
    "line. In this model the line for a heated share and the line for uniform gas are the two ends of one transport problem. Where a reactor lies between "
    "them depends on how fast the CO burns back compared with the cooling, which this page does not compute.",
    a=B["c6_share_line"], b=B["c13_eta_001"], c=B["c13_eta_01"], r=np.sqrt(0.1), d=100 * arc["eta"][5])
say("**What changes the loss.** If more energy goes into the core so that the conversion stays at 10 %, <<a:.1f>> % is left at $\\tau$ = 0.1. The best even core up to 5000 K keeps <<b:.1f>> %. "
    "The shape of the core matters too: a parabolic enthalpy profile gives at most <<c:.1f>> % before any heat spreads, because not all of the gas is at the "
    "best temperature, and <<d:.1f>> % at $\\tau$ = 0.1. The 48 % is reached only by a core at one temperature. A diffusivity that rises as $T^{0.7}$ (referred to the ceiling temperature) leaves <<e:.1f>> instead of <<f:.1f>> % at $\\tau$ = 0.1 "
    "for a core that starts at the ceiling. The gas is taken not to expand; that effect is not computed.",
    a=B["s_keep_01"], b=B["s_best_01"], c=B["s_bowl_0"], d=B["s_bowl_01"], e=B["s_expo_01"], f=B["c13_best_01"])
say("**ESTIMATE of $\\tau$ for a real arc, an order of magnitude only.** Printed inputs: thermal conductivity 1.4 W/(m K) at 3000 K and 160 mbar (van den Bekerom et al., p. 10); "
    "arc radius 0.5 to 0.575 mm and 8 ms in the arc, both assumed in the model of Sun et al. (2017, PDF pp. 8 and 9); radius about 1 mm and a cycle of 10 ms (Wang et al., manuscript pp. 7 and 13). With density and heat "
    "capacity from the equilibrium of this page, and a conductivity taken as independent of pressure, $D$ at 1 atm is about <<D:.0e>> m²/s. Then $\\tau$ over the time in the arc is about <<a:.0f>> to <<b:.0f>>, and $\\tau$ = 0.1 is passed "
    "in roughly <<c:.0f>> to <<d:.0f>> microseconds. On these numbers heat leaves the arc while it burns, so the gas that passes the arc need not be the gas that is heated; and the 45 % of the example "
    "would need its CO to be frozen within some ten microseconds. No reactor number on this page rests on this estimate.",
    D=B["x_est_D"], a=B["x_est_tau_min"], b=B["x_est_tau_max"], c=B["x_est_us_min"], d=B["x_est_us_max"])

# %% [markdown]
# ### The numbers of the opening under other choices

# %%
print(f"{'choice':<34}{'ceiling':>9}{'its local X':>13}{'T needed':>10}{'eta there':>11}{'line':>8}{'tau = 0.1':>11}")
print(f"{'':<34}{'%':>9}{'%':>13}{'K':>10}{'%':>11}{'%':>8}{'%':>11}")
for label, v in B["opening"]:
    print(f"{label:<34}{v[0]:>9.1f}{v[1]:>13.1f}{v[2]:>10.0f}{v[3]:>11.1f}{v[4]:>8.1f}{v[5]:>11.1f}")
print("columns 4 to 7: conversion 10 % of all the gas with the heated share of the row (20 % unless stated)")

# %% [markdown]
# ## Validation
#
# - **Check table.** Every row was computed by another script. The rows for the limit solve the same balances with
#   another root finder, and the rows for heated shares 0.05, 0.1 and 0.4, best cores and crossings use the same series: they
#   guard the transcription. The rows for 20 % heated and constant diffusivity compare pymrm with the series, a different
#   method. The rows with $D(T)$ share the finite volumes with pymrm and differ in the time integration.
# - **The limit by a second route.** `GibbsRoute` finds the equilibrium from element potentials and repeats the search for the best
#   temperature. It shares only the thermodynamic data with `Gas`; the second data set tests those.
# - **Spreading.** pymrm against the Bessel series, with the order of convergence and the two ends of the problem.

# %%
print("efficiency (%) of the core at the ceiling, and orders of convergence")
print("tau                      " + "".join(f"{t:>10g}" for t in M.TAUS))
for n, v in zip(C.ladder, base["table"]):
    print(f"pymrm, {n:3d} rings         " + "".join(f"{100 * x:>10.5f}" for x in v))
print("extrapolated             " + "".join(f"{100 * x:>10.5f}" for x in base["eta"]))
print("Bessel series            " + "".join(f"{100 * x:>10.5f}" for x in base["exact"]))
for label, q in (("core at the ceiling", base), ("arc of the opening", arc)):
    print(f"{label}: order from the three grids  " + " ".join(f"{x:.2f}" for x in q["orders"]))
    print(f"{label}: order against the series    " + " ".join(f"{x:.2f}" for x in q["against"][1][:6]))
say("**Order.** The window 1.9 to 2.1 was fixed for the order from the three grids at the five read-outs from $\\tau$ = 0.01 to 1, for the core at the ceiling: <<a:.2f>> to <<b:.2f>>. "
    "The arc of the opening gives <<c:.2f>> to <<d:.2f>>. At $\\tau$ = 0.003, which is not one of the five read-outs, the core at the ceiling gives <<e:.2f>>. "
    "At $\\tau$ = 5 all grids agree to round-off and there is no order. The extrapolated values agree with the series within <<g:.0e>> relative at $\\tau$ = 0.01 and 0.1 (threshold 2e-4).",
    a=B["c12_order_min"], b=B["c12_order_max"], c=arc["order_min"], d=arc["order_max"], e=base["orders"][0], g=1e-6)
assert max(B["c11_gap"], B["c13_gap"]) < 1e-6
_T = np.linspace(400.0, 5900.0, 1101)
_q, _b = G.state(_T), G.best()
_slack = float(np.max(_q.X / (_b.X / _b.H * _q.H) - 1))
_slope = np.diff(_q.X) / np.diff(_q.H)
assert _slack < 1e-12 and np.all(np.diff(_slope[_q.H[1:] > _b.H]) < 0)
say("**Identities (they hold by construction and test the coding only).** No temperature lies above the ceiling: on 1101 temperatures from 400 to 5900 K the conversion never exceeds "
    "the tangent through the origin by more than 1e-12 relative, and above the ceiling temperature $X(H)$ is concave, so there a spread of temperatures "
    "cannot beat the uniform line. The total enthalpy in the pymrm model is constant within 1e-10 relative (here <<b:.0e>>). "
    "At $\\tau$ = 5 the efficiency equals that of uniform gas with the same energy, <<f:.2f>> %, within 1e-5 relative (here <<g:.0e>>).",
    b=max(B["c15_balance"], B["c15_arc"]), f=base["far_eta"], g=max(B["c14_far_gap"], B["c14_arc"]))

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time and shows
# which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
W = lambda a, b, note: dict(min=a, max=b, basis="chosen", note=note)   # noqa: E731
SPEC = [  # (name, kind, options)
    ("c1_max_units", "bound", dict(max=1.0, basis="chosen", note="eight printed percentages, units of the last digit")),
    ("c1_rounds", "exact", dict(margin=B["c1_margin"], min_margin=0.01, note="of 8 printed percentages that are the rounded value")),
    ("c2_cost_gap", "bound", dict(max=0.01, basis="chosen", note="relative, against 602 kJ/mol")),
    ("c2_cost", "value", V(1e-6)),
    ("c3_width", "bound", dict(min=0.0, basis="chosen", note="atm; the windows of the conversions at 2000 and 3500 K meet")),
    ("c3_inside", "bound", dict(min=0.0, basis="chosen", note="atm; distance of 1 atm to the nearer end")),
    ("c3_lo", "value", V(1e-6)), ("c3_hi", "value", V(1e-6)),
    ("fig2_rms_X", "value", V(1e-4)), ("fig2_rms_eta", "value", V(1e-4)), ("fig24_rms", "value", V(1e-4)),
    ("c4_eta", "bound", W(47.9, 48.1, "ceiling at 1 atm, %")), ("c4_X", "bound", W(69.4, 69.8, "its local conversion, %")),
    ("c4_gibbs_gap", "bound", dict(max=1e-8, basis="tolerance", note="ceiling and its conversion against the Gibbs route, 0.05, 1, 10 atm")),
    ("c5_gap", "bound", dict(max=0.1, basis="chosen", note="points, second set of thermodynamic data")),
    ("c5_second_set", "value", V(1e-6)),
    ("c6_line", "bound", W(19.3, 19.7, "all gas heated, X = 10 %")), ("c6_share_line", "bound", W(45.3, 45.7, "20 % heated, X = 10 %")),
    ("c6_gibbs_gap", "bound", dict(max=1e-8, basis="tolerance", note="both states of the example against the Gibbs route")),
    ("c6_T", "value", V(1e-5)),
    ("c7_below_line", "bound", dict(min=2.0, basis="chosen", note="points of 45 % above the line")),
    ("c7_below_ceiling", "bound", dict(min=2.0, basis="chosen", note="points of 45 % below the ceiling")),
    ("c8_count", "exact", dict(margin=B["c8_margin"], min_margin=0.6, note="DIGITISED markers above the ceiling; margin in points")),
    ("c8_kim", "exact", dict(note="of them Kim [160]")), ("c8_sun", "exact", dict(note="of them Sun (Calc.) [97]")),
    ("c8_super", "exact", dict(margin=B["c8_super_margin"], min_margin=0.6, note="DIGITISED markers above the super-ideal value")),
    ("highest_below", "value", V(1e-6)), ("lowest_above", "value", V(1e-6)),
    ("c9_low", "bound", W(50.8, 51.0, "0.05 atm")), ("c9_high", "bound", W(45.2, 45.4, "10 atm")), ("c9_atm_45", "value", V(1e-5)),
    ("c10_super", "bound", dict(min=62.0, basis="chosen", note="super-ideal quench at 1 atm, 60 % by more than 2 points")),
    ("c10_super_value", "value", V(1e-6)), ("c10_atm_60", "value", V(1e-5)),
    ("c11_gap", "bound", dict(max=2e-4, basis="chosen", note="core at the ceiling, tau 0.01 and 0.1, pymrm against the series")),
    ("c12_order_min", "bound", dict(min=1.9, max=2.1, basis="theory", note="five read-outs, tau 0.01 to 1, three grids")),
    ("c12_order_max", "bound", dict(min=1.9, max=2.1, basis="theory", note="the same, largest")),
    ("c12_roundoff_ratio", "bound", dict(min=1e3, basis="tolerance", note="finest grid difference over the error of the enthalpy balance")),
    ("c13_eta_001", "bound", W(38.3, 38.7, "arc of the opening, tau 0.01")), ("c13_eta_01", "bound", W(22.7, 23.1, "arc of the opening, tau 0.1")),
    ("c13_gap", "bound", dict(max=2e-4, basis="chosen", note="the arc, pymrm against the series")),
    ("c13_best_01", "value", V(1e-4)),
    ("c14_far_gap", "bound", dict(max=1e-5, basis="chosen", note="tau 5 against uniform gas of the mean energy")),
    ("c14_arc", "bound", dict(max=1e-5, basis="chosen", note="the same for the arc")),
    ("c15_balance", "bound", dict(max=1e-10, basis="identity", note="total enthalpy, core at the ceiling")),
    ("c15_arc", "bound", dict(max=1e-10, basis="identity", note="total enthalpy, the arc")),
    ("c16_lo", "bound", W(0.1126, 0.1146, "least heated share for (10 %, 45 %)")), ("c16_hi", "bound", W(0.2061, 0.2081, "largest heated share")),
    ("c16_margin", "bound", dict(min=0.0, basis="chosen", note="20 % lies inside")),
    ("c17_lo", "value", V(1e-5)), ("c17_hi", "value", V(1e-5)), ("c17_line", "value", V(1e-5)), ("c17_share", "value", V(1e-5)),
    ("s_best_01", "value", V(1e-4)), ("s_bowl_0", "value", V(1e-4)), ("s_bowl_01", "value", V(1e-4)), ("s_keep_01", "value", V(1e-4)), ("s_expo_01", "value", V(1e-4)),
    ("x_X_1200", "value", V(1e-4)), ("x_X_2400", "value", V(1e-5)), ("x_X_2700", "value", V(1e-5)), ("x_eta_2400", "value", V(1e-5)), ("x_eta_2700", "value", V(1e-5)),
    ("x_est_tau_min", "value", V(1e-3)), ("x_est_tau_max", "value", V(1e-3)), ("x_est_us_min", "value", V(1e-3)), ("x_est_us_max", "value", V(1e-3)),
]


def derive(q):
    """The super-ideal value is claimed twice, as a verdict and as a number."""
    return dict(q, c10_super_value=q["c10_super"]) if "c10_super" in q else dict(q)


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)

# the numbers typed in the opening
for literal, name in (("48", "c4_eta"), ("70", "c4_X"), ("3060", "c6_T"), ("45", "c6_share_line"), ("19", "c6_line"), ("23", "c13_eta_01")):
    claims.says(literal, name)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("no O atoms", replace(C, atoms=1e-30), ("printed", "limits", "example", "marker", "cores")),
    ("energy cost by the recipe of the text", replace(C, recipe=True), ("printed",)),
    ("10 atm instead of 1 atm", replace(C, p_atm=10.0), ("example",)),
    ("enthalpy of O 5 kJ/mol higher in the second data set", replace(C, second_set_shift=5.0), ("limits",)),
    ("ceiling of the example at 20 atm", replace(C, ceiling_atm=20.0), ("example",)),
    ("line read at the conversion of the heated share", replace(C, line_at_share=True), ("example",)),
    ("all gas heated instead of 20 %", replace(C, share=1.0), ("example",)),
    ("pressure not passed on (1 atm for 0.05 and 10 atm)", replace(C, low_atm=1.0, high_atm=1.0), ("limits",)),
    ("O atoms make no CO in the super-ideal quench", replace(C, super_atoms=False), ("limits", "markers")),
    ("markers compared with the line", replace(C, marker_level="line"), ("markers",)),
    ("markers compared with the super-ideal value", replace(C, marker_level="super"), ("markers",)),
    ("example at 40 % efficiency", replace(C, point=(0.10, 0.40)), ("example",)),
    ("example at 47 % efficiency", replace(C, point=(0.10, 0.47)), ("example", "crossings")),
    ("efficiency target 62 %", replace(C, target=0.62), ("crossings",)),
    ("diffusivity 5 % high in pymrm only", replace(C, diffusivity=1.05), ("arc", "base")),
    ("backward Euler", replace(C, euler=True), ("arc", "base")),
    ("divergence with nu = 0", replace(C, nu=0), ("arc", "base")),
    ("core at the ceiling temperature instead of the arc", replace(C, core="best"), ("arc",)),
    ("mean energy of the far end 10 % high", replace(C, mean_energy=1.1), ("arc", "base")),
    ("D as T^1.0 instead of T^0.7", replace(C, expo=1.0), ("variable",)),
    ("thermal conductivity ten times lower", replace(C, conductivity=0.14), ("estimate",)),
]
claims.define_rows([r[0] for r in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run_studies(S, cfg, only))
    for name, _, _ in SPEC:
        if name in Db and np.isfinite(Db[name]):
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _t

# %%
print(f"{'injected defect or competing reading':<56} {'failed':>6}  examples (claim: value with the defect)")
for row, _, _ in ROWS:
    hit = [(n, x) for r, n, x, caught in BREAK if r == row and caught]
    print(f"{row:<56} {len(hit):6d}  " + "; ".join(f"{n}: {x:.4g}" for n, x in hit[:3]))
_caught = {n for _, n, _, c in BREAK if c}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That gliding arcs are thermal, or hot enough for the ceiling. That the review's conclusion is wrong: it has
# other support. That a given marker is or is not at equilibrium. That ideal quenching is reached in a reactor. That 48 %
# still holds when heat is recovered.

# %% [markdown]
# ## What pymrm adds
#
# The limit, the ceiling and the lines for a heated share (R1 to R3) need one root solver per temperature and nothing from
# pymrm. pymrm carries the spreading model of R4 only: `construct_grad` and `construct_div` for the radial transport, `NumJac` for the
# equilibrium rows and `newton` for both together, plus the checks. With a constant diffusivity the series does the same
# job; with a diffusivity that depends on temperature it does not apply, and the pymrm model needs one argument.
#
# The argument that heating a part of the gas lifts the thermal efficiency is that of van den Bekerom et al. (2019). They also write that "only the
# energy efficiencies have to be compared" (p. 12), without the conversion, and that "only few plasma reactors reported in literature outperform the best possible
# thermal efficiency" (p. 10). Vermeiren and Bogaerts (2020, manuscript pp. 3 and 4) say that the power in gliding arcs goes into a limited gas volume, which gives "a much higher local
# SEI", and that most such plasmas appear close to thermal equilibrium; by that they mean equal gas and
# vibrational temperatures, not chemical equilibrium. This page puts the numbers into the review's conversion plot, for any distribution of
# heat and with the loss by spreading.

# %% [markdown]
# ## Reuse
#
# - **Judge a point by its efficiency first.** `Gas(thermo, p_bar).ceiling(X)` gives the largest efficiency that equilibrium with ideal
#   quench allows at the total conversion `X` (a fraction, not a percentage). It was tried from 0.01 to 10 atm and raises outside that range, and for conversions that need more than
#   5000 K. A point below it is not proof of a thermal reactor.
# - **Ask which share would have to be hot.** `Gas(...).window(X, eta)` returns the smallest and the largest heated share for
#   which equilibrium allows the point. Compare them with the share that your reactor heats, and the temperature
#   `at_x(X / share).T` with a measured one. It raises for a point at or above the ceiling, and above the line at conversions where no gas can stay cold.
# - **State pressure, quench and heated share with any "thermal limit".** Each moves it: see the table of the opening's numbers.
# - **Spreading for other cores.** `HotCore(gas, share, n, ratio).march(m)` takes another share, core enthalpy (over $H^*$) and pressure. Run two grids and
#   extrapolate. It assumes equilibrium everywhere, so it gives the loss when CO burns back at once.
# - **Related pages:** `D3.8` and `I1.9` (equilibrium with an energy balance), `J6.9` and `A3.15` (radial transport along a tube).

# %%
for p, X, eta in ((0.3, 0.03, 0.42), (3.0, 0.40, 0.42)):
    gas = M.Gas(S.nasa, p * M.P_ATM)
    lo, hi = gas.window(X, eta)
    print(f"{p:g} atm, X = {100 * X:.0f} %, efficiency {100 * eta:.0f} %: ceiling {100 * gas.ceiling(X):.1f} %, heated share {lo:.3f} to {hi:.3f}, "
          f"local temperature {float(gas.at_x(X / hi).T):.0f} to {float(gas.at_x(X / lo).T):.0f} K")
for X, eta in ((0.10, 0.60), (0.90, 0.46), (0.10, 45.0)):
    try:
        G.window(X, eta)
        raise AssertionError("must raise")
    except ValueError as err:
        print(f"1 atm, X = {X:g}, eta = {eta:g}: {err}")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

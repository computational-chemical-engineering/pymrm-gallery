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
# title: "Vermeiren and Bogaerts (2020): why heated CO2 passes its equilibrium there, and what that means for cooling"
# description: "A published kinetic model of CO2 splitting gives 81 % conversion for CO2 that is only heated, where chemical equilibrium has 69 %. The page tests the printed rate constants against equilibrium, finds the pair that makes most of the difference, and repeats the calculation with sets whose pairs fit. The sets that fit ask for faster cooling than the printed constants do: 0.6 to 1.5 million K/s in place of 0.04 to keep nine tenths of the CO at 100 mbar, while the cooling constant of the paper that does this differs by a factor of 43 between them."
# categories: [sec:J, struct:S1, struct:S6, tier:T3, data:tier2]
# date: 2026-12-28
# ---
#
# # Vermeiren and Bogaerts (2020): why heated CO2 passes its equilibrium there, and what that means for cooling
#
# **Catalog ID:** `J6.11` · **Structures:** `S1`, `S6` · **Tier:** T3
#
# Hot CO2 splits into CO and oxygen, and the CO burns back to CO2 unless the gas is cooled fast. For CO2 that is only heated, with 4 eV per molecule at 100 mbar and no plasma effect,
# and cooled at once at its highest conversion, Vermeiren and Bogaerts (2020) calculate that 81 % stays split, where chemical equilibrium at that energy has 69 %.
# **Most of the difference comes from one pair of their rate constants: those printed for CO2 + O → CO + O2 and for its reverse have a ratio more than twenty times the equilibrium
# constant, and this page's copy of the calculation falls from 77 % with the printed constants to between 59 % and 68 % with that pair made to fit or with published sets whose pairs fit.** Their advice, to cool fast from the highest conversion,
# stands; the five sets tried here whose pairs fit all ask for faster cooling than the printed constants do: to keep nine tenths of the CO, 0.6 to 1.5 million K/s on a straight line in time to 300 K, against 0.04.
# The authors ask for caution with their absolute values and rely on the trends, so the conversion is no design value, and the cooling rate only a guide at these conditions.
#
# In these sentences *conversion* is the share of the CO2 that has been split; 4 eV per molecule is 386 kJ per mole of CO2; *cooled at once* means that the gas drops to 300 K so fast
# that nothing reacts on the way (a *quench*). "Fit" means that the ratio of the two constants equals the equilibrium
# constant, as it must when both describe the same reaction in both directions (for the set of van den Bekerom et al. it does so within a factor of 2.5 at 1500 to 4000 K).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.28.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J6.11-vermeiren-bogaerts-co2-quench"  # equals the page directory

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
# Imports. numpy and scipy: the closed parcel. pymrm (in model.py): construct_grad, construct_div,
# construct_coefficient_matrix and newton for the ring model, checks.* for roots, orders and the Jacobian.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, cite_data, load_claims, load_data, load_meta
import model as M
from model import NAMED, SETS, CoreSpec, Spec

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}


def say(text, **v):
    """Prose whose numbers are written by code (``<<name:format>>``), so they cannot drift."""
    display(Markdown(re.sub(r"<<([^<>]+)>>", lambda m: format(v[m.group(1).partition(":")[0]], m.group(1).partition(":")[2]), text)))


LABEL = {"S4": "Table S4 as printed", "S4_N5new": "Table S4, pair 2 made to fit by N5", "S4_N2new": "Table S4, pair 2 made to fit by N2",
         "S4_rrr": "Table S4, all pairs made to fit", "GRI": "GRI-Mech 3.0", "KV": "Kotov et al. 2023", "B1": "Van den Bekerom et al. 2019",
         "CK": "Ranzi et al. 2017"}
COLOR = {"S4": "#D55E00", "S4_N5new": "#0072B2", "S4_N2new": "#56B4E9", "S4_rrr": "#999999", "GRI": "#009E73", "KV": "#CC79A7",
         "B1": "#E69F00", "CK": "#000000"}

# %% [markdown]
# ## Background
#
# CO2 can be split into CO and oxygen by an electric discharge. In *warm* discharges (microwave, gliding arc) the gas gets so hot, 3000 to 4000 K,
# that heat alone splits it. The CO is then easily lost again: while the gas cools, CO burns back to CO2. Vermeiren and Bogaerts ask when and
# how fast the gas must be cooled, with a model of one parcel of gas. As a reference they also run the model with heat only, no plasma. This
# page is about that reference case.
#
# Page `J6.10` found that its printed result lies above chemical equilibrium and at the value of a gas in which O2 cannot split
# into atoms, and left the reason open. The reason is looked for here in the list of reactions, which the paper prints in its supporting
# information.
#
# The authors do not present the number as exact. They write that they "focus more on the overall trends, rather than on the absolute values"
# (p. 7), because uncertainties in the neutral reactions "can lead to higher deviations at the higher temperatures considered here", above the 2000 K of the study they quote (p. 7), and
# that their values "should thus be considered with caution" while the trends "should be reliable" (p. 33). They find reasonable agreement with the model of Kotov and Koelman, with a maximum energy efficiency of about 40 % at 4 eV per molecule,
# and quote measured efficiencies up to 48 %, and around 50 % with quenching, but call an exact comparison with experiments difficult (pp. 33 and 34). Their own 81 % is an efficiency of 59 % (p. 33). Pages are those of the authors' manuscript.
#
# **Others on the same question.** That the constants of a reaction and its reverse must have the equilibrium constant as ratio is textbook knowledge.
# Van de Steeg et al. (2021) compared three sets used for hot CO2: Butylkin, GRI-Mech, and one derived from the NIST database, which Kozak et al., Koelman et al. and Pietanza et al. used (p. 2877).
# They state that all three reasonably approach the equilibrium composition at long times (p. 2877), and that the Kozak and GRI-Mech schemes are similar in CO production and power, although with the Kozak scheme the production of CO from CO2 + O exceeds that from the splitting
# of CO2 at 120 mbar, which gives a negative O atom production rate that they call physically unfeasible (p. 2880). R1 compares pair 2 of Table S4 with that of Koelman et al.; the rest of their set, and those of Kozak et al. and Pietanza et al., were not compared. Wolf et al. (2020, section on model accuracy) write of the
# chemical mechanism they use that thermodynamic consistency is ensured while its characteristic time scales remain to be validated. Van den Bekerom et al. (2019, p. 8) already ran a parcel in which the plasma only heats the gas, with
# 8 pairs of balanced reactions. Kotov and Koelman (2019, section 3.3 and the text after it) report that technical mistakes in the input file of the Kozak-Bogaerts-Koelman model had to be corrected, in particular that the lowering of the activation energy of N1, N2 and N5
# for vibrationally excited reactants was not taken into account. They found a negligible effect on a barrier discharge and expect a large one on conversion in microwave discharges. That example concerns excited gas; whether other corrections touch Table S4 was not checked.
# Wolf et al. (2020, introduction and p. 22) cite global kinetics models for a cooling rate of at
# least $10^6$ K/s and model a hot core that mixes with colder gas; Kotov et al. (2023) do the latter for a microwave torch at
# 0.2 to 0.9 bar, without turbulence, and find the calculated conversions in good agreement with experiment, the temperatures not. The test of a rate set is therefore not new; its application
# to this table is what the page adds.

# %% [markdown]
# ## The published model
#
# **One parcel at constant pressure.** Per mole of CO2 fed there are $n_i$ moles of CO2, CO, O2 and O; the conversion is $X = 1 - n_{CO_2}$ (Eq. 6).
# Three reactions matter in the heated gas (carbon atoms, ions and electrons are left out: in Table S4 every reaction that uses C needs C to be there already):
#
# | pair | forward | reverse | constants of Table S4 |
# |---|---|---|---|
# | 1 | CO2 + M → CO + O + M | CO + O + M → CO2 + M | N1, N4 |
# | 2 | CO2 + O → CO + O2 | CO + O2 → CO2 + O | N2, N5 |
# | 3 | O2 + M → 2 O + M | 2 O + M → O2 + M | N9, N8 |
#
# M is any collision partner. With $V$ the volume per mole of CO2 fed and $r_j$ the net rates,
#
# $$\frac{dn_i}{dt} = V\sum_j\nu_{ij}r_j,\qquad \frac{dH}{dt} = q(t) - V P_{ext},\qquad P_{ext} = c\,\frac{8\lambda(T)}{R^2}(T-300\,\mathrm{K}),$$
#
# with $\lambda = (0.071\,T - 2.33)\cdot10^{-3}$ W/(m K) and $R = 7$ mm (Eq. 9, p. 11). The factor $c$ is the cooling constant of the paper: it multiplies the heat loss by plain conduction in a tube of 7 mm radius, so $c = 1$ is conduction alone. The enthalpy $H$ replaces the paper's temperature equation (Eq. 8), whose heat capacity
# ratio and reaction heats are not given as numbers.
#
# **The story of a parcel.** CO2 at 300 K is heated with 2 to 5 eV per molecule. After the heating the conversion still rises for some
# milliseconds; at its maximum the gas is cooled in one of three ways: at once to 300 K; slowly, with $c = 0.001$; or with a chosen larger $c$.
#
# **The test.** At equilibrium every reaction runs as fast forward as back. So the two constants of a pair must obey
# $k_f/k_r = K(T)$, and
#
# $$\rho = \frac{k_f/k_r}{K(T)}$$
#
# is 1 for a pair that fits. Pair 2 has two molecules on each side and no partner M, so its $\rho$ depends on no unit and no pressure.
# The paper computes rates with vibrational levels; its supporting information (S-7) scales them so that at one common temperature the sum over the levels is the plain
# constant of Table S4, so for gas that is only heated the test applies to the table as it stands.

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed and used as printed:** the constants, $\lambda$, $R$, 100 mbar, 300 K, $c = 0.001$ while the gas is heated and in slow cooling.
#
# **CHOSEN by this page:**
#
# - The thermal case gets the power profile of the plasma (Eq. 4, p. 9), whose values are not printed. The marks of Fig. 1(a) show that this power falls: the first eV takes 0.22 ms, the fourth 1.34 ms (DIGITISED). For simplicity constant power is used, over the times at which the plasma has received 2, 3, 4 and 5 eV (0.975, 2.12, 3.46 and 4.77 ms). Power that falls in steps between these marks is run in R3.
# - The factors of N4 are printed for CO2, CO and O2 (7, 3, 12). For M = O the factor 1 is taken.
# - Heats and equilibrium constants come from the NASA data of page `J6.10`.
# - Slow cooling lasts 1000 s, the time at 300 K after a quench 100 s, "nine tenths of the CO" is the target for cooling.
# - *Made to fit*: one constant of a pair is kept and the other is computed from it and $K(T)$. Whether one or both are off is not established, so both ways are run.
#
# **The rate sets.** Beside Table S4: Van den Bekerom et al. (2019, Table 1), eight pairs with both constants printed, which they take from den Harder and Butylkin (van de Steeg et al. write that the rates obtained with the Butylkin data set "overestimate CO production consistently" and that at 120 mbar they show, "even beyond the error margins, a power consumption above 1000 W", p. 2880); GRI-Mech 3.0, a
# combustion mechanism, read from its own file; the CO2 set of Kotov et al. (2023, Table 2), GRI-Mech for most rows and two other
# compilations for two rows with O2 and O as partner (its rows with C atoms are left out, as for Table S4); the gas-phase file of Ranzi et al. (2017), made for biomass pyrolysis; and Table S4 with all three
# pairs made to fit (recombination constants kept). GRI-Mech, Kotov and Ranzi print one direction and get the other from equilibrium, so they
# fit by construction, and they have nearly the same N5: they are not three independent witnesses. No set is called the best here; van de Steeg et al. recommend GRI-Mech and ask for a
# new evaluation.

# %%
P_LOW, P_HIGH, SHARE = 1e4, 1e5, 0.9        # Pa (100 mbar of the paper; 1 bar, CHOSEN); share of the CO to keep (CHOSEN)
CORES = (1e-3, 3e-3, 1e-2)                  # core radii, m (CHOSEN; microwave filaments of Wolf et al., PSST 29, 025005, p. 5: 2 to 10 mm)

# %% [markdown]
# ## The data
#
# - `rate-constants.csv`: every constant used, in its printed unit. Three GRI-Mech constants were compared with their conversion to SI
#   printed by Kotov et al. (the cell below does it).
# - `nasa-tm4513-gas.csv` of page `J6.10`. That page states about these rows: they come from the data file of Cantera, not from the report; its second
#   thermodynamic data set changes the best efficiency at 1 atm by less than 0.1 point. Neither affects this page. Its equilibrium at 4 eV is printed
#   beside the one computed here (R1).
# - `ranzi-2017-thermo.csv`: a second set of thermodynamic data, for the check of the main ratio and of some check values.
# - Three files with values DIGITISED from the figures of the paper. The figures are vector drawings, so the coordinates are those of the
#   drawn lines (within 0.05 % of an axis). They are results of the paper's *model*, not measurements.
# - `check_values.csv`: values computed by independent routes, see Validation.

# %%
rates = load_data("rate-constants.csv", page=PAGE)
of_four = lambda d: list(d[d.species.isin(M.SPECIES)].itertuples())
J610 = "J6.10-snoeckx-bogaerts-plasma-co2-thermal-limit"
lab = M.Lab(list(rates.itertuples()), of_four(load_data("nasa-tm4513-gas.csv", page=J610)))
second = M.Lab(list(rates.itertuples()), of_four(load_data("ranzi-2017-thermo.csv", page=PAGE)))
bars = load_data("vermeiren-2020-thermal-bars.csv", page=PAGE)
single = load_data("vermeiren-2020-single-readings.csv", page=PAGE).set_index("quantity")["value"]
fig11 = load_data("vermeiren-2020-fig11-final.csv", page=PAGE)
for name in ("rate-constants.csv", "vermeiren-2020-thermal-bars.csv"):
    print(cite_data(load_meta(name, page=PAGE)))


def drawn(figure, column, eV=(2, 3, 4, 5)):
    """One column of the drawn bars of the thermal case."""
    d = bars[bars.figure == figure].set_index("SEI_eV")[column]
    return np.array([d.loc[e] for e in eV])


BARS = dict(quick=drawn(12, "X_quench_at_max_pct"), slow=drawn(12, "X_no_quench_pct"), T_max=drawn(12, "Tmax_K"))

print("\nGRI-Mech constants converted here / printed in SI by Kotov et al. (2023):")
one = {m: np.eye(4)[i] for i, m in enumerate(M.SPECIES)}
low = lambda s, T, m, j: s.constants(T, one[m] * 1e10)[1][j] / 1e10          # so thin that the fall-off does not count
gri, kot = lab.kinetics("GRI"), lab.kinetics("KV")
conversion = {f"pair {j + 1}, M = {m}": low(gri, 3000.0, m, j) / low(kot, 3000.0, m, j)
              for j, m in ((0, "CO2"), (0, "CO"), (0, "O2"), (2, "CO2"), (2, "CO"))}
conversion["pair 2"] = gri.constants(3000.0, one["CO2"])[1][1] / kot.constants(3000.0, one["CO2"])[1][1]
print("  " + "; ".join(f"{k} {v:.4f}" for k, v in conversion.items()))

# %% [markdown]
# ## PyMRM implementation
#
# **The closed parcel is an ordinary differential equation and needs no pymrm:** `Parcel` integrates the amounts of CO and O and the enthalpy with SciPy (LSODA),
# and finds the maximum as the event where the net production of CO changes sign. Cooling constants that keep a given share are roots
# (`pymrm.checks.find_roots`, one root required).
#
# **The ring model `Core` is the pymrm part.** A hot core of dissociated gas flows along a tube beside cold CO2 and mixes with it by diffusion and conduction. It
# is a reduced form of the ring model of Wolf et al. (2020): no heat source, no turbulence, no heat loss at the wall. All rings carry the same molar flux $G$ of carbon. With
# $Z = z/G$ (unit m³ s/mol) as marching variable, every term below is in mol/(m³ s):
#
# $$\frac{dn_i}{dZ} = \frac1r\frac{d}{dr}\Bigl(r\,\Gamma\frac{dn_i}{dr}\Bigr) + \sum_j\nu_{ij}r_j,\qquad
#   \frac{dH}{dZ} = \frac1r\frac{d}{dr}\Bigl(r\,\Gamma\frac{dH}{dr}\Bigr),\qquad dt = c_C\,dZ,\quad c_C = \frac{p}{RT\sum n_i}.$$
#
# - $\Gamma = \lambda/c_{p,CO_2}$, one value for heat and all species (CHOSEN: Lewis number 1).
# - `construct_grad` with $d/dr = 0$ at the axis and the wall, `construct_div` with `nu=1` (cylinder); the harmonic mean of $\Gamma$ at the
#   faces; the edge of the core is a face.
# - Fields per ring: four amounts and $H/10^5$. The reaction source and its Jacobian are exact (complex step), also through $T(n, H)$ and $\Gamma(T)$, because the O
#   atoms fall to amounts for which a fixed difference step is too coarse.
# - 150 steps, growing geometrically, of a two-stage L-stable scheme; `newton` in every stage.

# %%
# The check table: every function against values from independent routes, before the first result.
_s = time.time()
PAPER = (single["X_max_4eV"] / 100, single["O_density_over_beta_at_max"] * 1e6, 3050.0)   # K: Fig. 3(d) draws 3049, p. 27 prints 3050
gaps = assert_check_values(M.check_table(lab, second, PAPER), page=PAGE)
TIMES["check table"] = time.time() - _s

# %% [markdown]
# ## Results
#
# ### R1. The printed pairs against equilibrium

# %%
T_AXIS = np.linspace(1500, 4200, 109)
rho = {s: lab.kinetics(NAMED[s]).ratios(T_AXIS) for s in LABEL}
rho_at = {T: lab.kinetics("S4").ratios(T)[:, 0] for T in (2000, 3000, 4000)}
print("ratio of the printed constants over the equilibrium constant, Table S4, M = CO2")
print("T, K     pair 1    pair 2    pair 3    pair 3 if the prefactor of N9 were 3.0e-12")
for T, v in rho_at.items():
    print(f"{T}   {v[0]:8.3f}  {v[1]:8.1f}  {v[2]:8.2e}  {lab.kinetics(NAMED['S4_n9']).ratios(T)[2, 0]:8.2f}")
B1_PAIRS = M.printed_pairs(lab, "B1", np.linspace(1500, 4000, 251))
RHO = dict(low=min(v[1] for v in rho_at.values()), main=rho_at[3000][1], other=second.kinetics("S4").ratios(3000)[1, 0])
cold_gas = np.array([1.0, 0, 0, 0])
K2 = lab.thermo.K(3000.0)[1]
k5 = {s: 1e6 * lab.kinetics(s).constants(3000.0, cold_gas)[1][1] for s in ("S4", "GRI", "KV", "CK", "B1")}
k2 = {s: 1e6 * lab.kinetics(s).constants(3000.0, cold_gas)[0][1] for s in k5}
print("\nat 3000 K, cm3/s:                 " + "".join(f"{LABEL[s][:22]:>24}" for s in k5))
print("CO2 + O -> CO + O2 (N2)          " + "".join(f"{v:24.2e}" for v in k2.values()))
print("CO + O2 -> CO2 + O (N5)          " + "".join(f"{v:24.2e}" for v in k5.values()))
claims.value("c1_rho2_3000", RHO["main"], rtol=1e-3)
claims.bound("c1_rho2_min", min(RHO["low"], RHO["other"]), min=20, basis="chosen", note="far from 1; threshold set with the planning value known")
claims.bound("c2_pairs_min", B1_PAIRS.min(), min=0.4, basis="chosen", note="the eight pairs of van den Bekerom et al. fit within a factor 2.5; set with the planning value known")
claims.bound("c2_pairs_max", B1_PAIRS.max(), max=1.1, basis="chosen", note="same")


def koelman(E_of=lambda d: d):
    """Pair 2 of Koelman et al.: largest distance from equilibrium at 1500 to 4000 K; at three temperatures N2 of Table S4 over theirs and their N5 over that of Table S4."""
    row = {r.direction: r for r in rates.itertuples() if r.set == "KO"}
    k = {d: (lambda T, d=d: row[d].A * np.exp(-row[E_of(d)].E / T)) for d in "fr"}
    T = np.linspace(1500, 4000, 251)
    out = dict(off=np.abs(M.pair_ratio(k["f"], k["r"], T, lab.thermo) - 1).max())
    for t in (2000.0, 3000.0, 4000.0):
        f, b = (np.asarray(x)[1] for x in lab.kinetics("S4").constants(t, cold_gas)[:2])
        out[f"n2_{t:.0f}"], out[f"n5_{t:.0f}"] = f / k["f"](t), k["r"](t) / b
    return out


KO = koelman()
claims.bound("c2_koelman_off", KO["off"], max=0.10, basis="chosen", note="N2 and N5 of Koelman et al. fit equilibrium within a tenth; set with the value known")
claims.value("c2_koelman_n2", KO["n2_3000"], rtol=1e-3)
claims.value("c2_koelman_n5", KO["n5_3000"], rtol=1e-3)
say("""**The two printed constants of pair 2 have a ratio about 26 times the equilibrium constant.** The factor is <<a:.1f>>, <<b:.1f>> and <<c:.1f>> at 2000, 3000 and 4000 K, and
<<d:.1f>> at 3000 K with the second set of thermodynamic data. N2 and N5 are taken from two different papers (references S32 and S36 of the supporting information), so
a fit is not built in. The authors state that uncertain constants of the neutral reactions can lead to larger deviations at their temperatures, above the 2000 K of the study they quote (p. 7).
Whether N2, N5 or both are off is **not established**: at 3000 K, N2 is close to the value of van den Bekerom et al. (<<e:.2f>> times), and N5 is <<f:.1f>> times below theirs; against the
file of Ranzi et al. N2 is <<g:.1f>> times higher and N5 <<h:.1f>> times lower.

Vermeiren and Bogaerts call their chemistry set a slightly reduced form of sets used earlier, one of them that of Koelman et al. (2017) (p. 6). That paper prints other constants for this pair (Table A3, p. 16; its gas is at 300 K).
Their ratio is within <<ko:.0f>> % of the equilibrium constant from 1500 to 4000 K; N2 and N5 cite partly the same sources there, so the fit may be built in. At 3000 K the N2 of Table S4 is <<ko2:.1f>> times higher than theirs and
its N5 <<ko5:.1f>> times lower; at 2000 K the factors are <<ko2a:.0f>> and <<ko5a:.1f>>, at 4000 K <<ko2b:.1f>> and <<ko5b:.0f>>.

The other two pairs do not fit either: pair 1 is at <<i:.3f>> and pair 3 at <<j:.1e>> at 3000 K. R3 shows that they do not cause the high conversion. Pair 3 would fit within <<k:.0f>> % at 3000 to 4000 K if the prefactor of N9 were
$3.0\\cdot10^{-12}$ in place of $3.0\\cdot10^{-16}$; why it does not fit is not established.

The <<n:d>> pairs that van den Bekerom et al. print in both directions lie between <<l:.2f>> and <<m:.2f>> from 1500 to 4000 K. They write that their reactions "are 8 pairs of balanced reactions" (p. 8).""",
    a=rho_at[2000][1], b=RHO["main"], c=rho_at[4000][1], d=RHO["other"], e=k2["S4"] / k2["B1"], f=k5["B1"] / k5["S4"], g=k2["S4"] / k2["CK"], h=k5["CK"] / k5["S4"],
    i=rho_at[3000][0], j=rho_at[3000][2], k=100 * (lab.kinetics(NAMED["S4_n9"]).ratios(np.linspace(3000, 4000, 21))[2].max() - 1), l=B1_PAIRS.min(), m=B1_PAIRS.max(), n=len(B1_PAIRS),
    ko=np.ceil(100 * KO["off"]), ko2=KO["n2_3000"], ko5=KO["n5_3000"], ko2a=KO["n2_2000"], ko5a=KO["n5_2000"], ko2b=KO["n2_4000"], ko5b=KO["n5_4000"])

# %% [markdown]
# ### R2. The paper's own maximum in the same test
#
# This needs no calculation of a parcel. For 4 eV the paper draws the conversion and the temperature at the maximum (Fig. 3), the density of O atoms there (Fig. S4) and the
# rates of the reactions (Fig. S2), all for the plasma case, which it calls mostly thermal at this energy.

# %%
def own_state(O_factor=1.0, back="rate_N5_over_beta_at_max"):
    """Reaction quotients over K at the paper's maximum, and the drawn rates of N2 and its reverse."""
    n, Q, e = M.paper_state(lab.thermo, PAPER[0], PAPER[1] * O_factor, PAPER[2])
    return dict(n=n, Q=Q, e=e, drawn=single["rate_N2_over_beta_at_max"] / single[back])


OWN = own_state()
claims.bound("c3_pair2", OWN["Q"][1], min=20, basis="chosen", note="far from 1, DIGITISED; set with the planning value known")
claims.bound("c3_pair3", OWN["Q"][2], max=0.01, basis="chosen", note="far from 1, DIGITISED; set with the planning value known")
claims.bound("c3_drawn_rates", OWN["drawn"], min=0.95, max=1.05, basis="chosen", note="the two rates drawn in Fig. S2 are equal within 5 %; set with the planning value known")
say("""At that maximum (<<X:.1f>> % conversion, <<T:.0f>> K, <<O:.4f>> O atoms per CO2 fed) the drawn rates of CO2 + O → CO + O2 and of its reverse are equal within
<<d:.0f>> %: the pair is at rest. At chemical equilibrium the product of the amounts, $n_{CO}n_{O_2}/(n_{CO_2}n_O)$, would equal $K$; here it is <<q:.0f>> times $K$, which is what
the ratio of R1 demands. For O2 = 2 O the same quotient is <<r:.4f>> times $K$: the gas has far fewer O atoms than an equilibrium gas. For the sum of
pairs 1 and 2, 2 CO2 = 2 CO + O2, the printed constants are off by a factor of <<s:.2f>> only (3000 K, M = CO2), which fits the finding of `J6.10` that the end state looks like an
equilibrium without O atoms. Energy does not forbid the state (it holds <<e:.2f>> of the 4 eV supplied); the sets whose pairs fit do not lead there (R3).""",
    X=100 * PAPER[0], T=PAPER[2], O=OWN["n"][3], d=100 * abs(OWN["drawn"] - 1), q=OWN["Q"][1], r=OWN["Q"][2], e=OWN["e"], s=rho_at[3000][0] * RHO["main"])

# %% [markdown]
# ### R3. The heated parcel: which pair makes the difference
#
# *Excess* below is the conversion at the maximum minus the equilibrium conversion of the same gas at the enthalpy it has there.

# %%
_s = time.time()
EQ, T_EQ = lab.thermo.at_energy(4, P_LOW)
POINT = {s: lab.top(NAMED[s]) for s in LABEL}
QUICK = {s: lab.quenched(NAMED[s]) for s in LABEL}
SLOW = {s: lab.slow(NAMED[s]) for s in LABEL}
print("4 eV per molecule, 100 mbar          maximum:  X, %   O/CO2 fed   T, K    ms    excess   | X after quench, %   after slow cooling, %")
for s in LABEL:
    q = POINT[s]
    print(f"{LABEL[s]:<44} {100 * q['X']:8.2f} {q['O']:10.4f} {q['T']:8.0f} {q['ms']:6.1f} {q['excess']:+9.4f} {100 * QUICK[s]:14.2f} {100 * SLOW[s]:18.2f}")
print(f"{'paper (DIGITISED: Fig. 12; maximum: plasma)':<44} {100 * PAPER[0]:8.2f} {OWN['n'][3]:10.4f} {single['T_at_max']:8.0f} {single['time_of_max_after_start']:6.1f} {'':>9} "
      f"{BARS['quick'][2]:14.2f} {BARS['slow'][2]:18.2f}")
print(f"{'equilibrium at 4 eV':<44} {100 * EQ[1]:8.2f} {EQ[3]:10.4f} {T_EQ:8.0f}")
v610 = load_claims(J610)
print(f"page J6.10, the same equilibrium: {v610['v_X']:.4f} % at {v610['v_T']:.2f} K; without O atoms {v610['v_X_bare']:.2f} %")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
for s in ("S4", "GRI", "B1"):
    a1.semilogy(T_AXIS, rho[s][1], color=COLOR[s], lw=2.2, ls={"GRI": "--"}.get(s, "-"), label=LABEL[s] + (" (one direction from K)" if s == "GRI" else ""))
a1.semilogy(T_AXIS, rho["S4"][0], color=COLOR["S4"], lw=1, ls="--", label="Table S4, pair 1: CO2 + M")
a1.semilogy(T_AXIS, rho["S4"][2], color=COLOR["S4"], lw=1, ls=":", label="Table S4, pair 3: O2 + M")
a1.axhline(1, color="k", lw=0.8)
a1.text(3500, 1.4, "1: the pair fits", fontsize=8)
a1.annotate(f"{RHO['main']:.0f} at 3000 K", (3000, RHO["main"]), (2300, 110), arrowprops=dict(arrowstyle="->"), fontsize=9)
a1.set(xlabel="temperature, K", ylabel="ratio of the two constants / equilibrium constant", ylim=(5e-5, 1e3),
       title="Do forward and reverse constants fit?\n(thick: CO2 + O = CO + O2)")
a1.legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1, 0.08))
for s in ("S4", "S4_N5new", "GRI"):
    t, y = POINT[s]["path"]
    a2.plot(1e3 * t, 100 * y[0], color=COLOR[s], lw=2.2, label=LABEL[s])
    a2.plot(1e3 * t[-1], 100 * QUICK[s], "o", color=COLOR[s], ms=7)
a2.axhline(100 * EQ[1], color="k", lw=1, ls="--")
a2.text(43, 100 * EQ[1] + 0.8, "equilibrium", fontsize=8, ha="right")
a2.plot(single["time_of_max_after_start"], BARS["quick"][2], "D", color="k", mfc="none", ms=9, label="paper, heated gas, after the quench (DIGITISED;\nits time is that of the plasma run)")
a2.set(xlabel="time since the heating started, ms", ylabel="conversion of CO2, %", ylim=(0, 100), xlim=(0, 44),
       title="4 eV per molecule, 100 mbar\n(dots: after the quench at the maximum)")
a2.legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
plt.show()

# %%
S4_SCORE = M.scored(lab, NAMED["S4"], BARS)
rounded = lambda v, f: " ".join(format(x, f) for x in v)
print("Table S4 as printed against the thermal bars of Fig. 12, at 2, 3, 4, 5 eV")
print("after the quench, %:   page", rounded(S4_SCORE["quick"], ".1f"), " paper", rounded(BARS["quick"], ".1f"), f" rms {S4_SCORE['rms']:.1f} points")
print("after slow cooling, %: page", rounded(S4_SCORE["slow"], ".1f"), " paper", rounded(BARS["slow"], ".1f"), f" rms {S4_SCORE['rms_slow']:.1f} points")
print("highest T, K:          page", rounded(S4_SCORE["T_max"], ".0f"), " paper", rounded(BARS["T_max"], ".0f"))
for figure, power in ((14, 100), (15, 3)):
    print(f"Fig. {figure}, heating {power} times faster here (CHOSEN), after the quench: page", rounded([100 * lab.quenched(NAMED["S4"], e, time=1 / power) for e in (2, 3, 4, 5)], ".1f"),
          " paper", rounded(drawn(figure, "X_quench_at_max_pct"), ".1f"))
c13 = (1e-2, 1e-1)
d13 = bars[bars.figure == 13].set_index("c")
print("Fig. 13, c = 0.01, 0.1 during heating too, after the quench: page", rounded([100 * lab.quenched(NAMED["S4"], c=c) for c in c13], ".1f"), " paper", rounded([d13.X_quench_at_max_pct[c] for c in c13], ".1f"))
c11 = (3e-3, 1e-2, 1.0, 100.0, 1000.0)
print("Fig. 11 (plasma), cooling with c = 0.003, 0.01, 1, 100, 1000 from the maximum: page", rounded([100 * lab.slow(NAMED["S4"], c=c) for c in c11], ".1f"),
      " paper", rounded([fig11.set_index("c2").X_final_pct[c] for c in c11], ".1f"))
claims.bound("c4_rms", S4_SCORE["rms"], max=5, basis="chosen", note="points of conversion, four bars DIGITISED; set with the planning value known")
claims.count("c4_T_max", np.abs(S4_SCORE["T_miss"][1:]), 0.02, above=False, min_margin=0.02, note="of 3 (3, 4 and 5 eV) within 2 %, DIGITISED; the rule set before the run asked for all three")
claims.value("c4_T_miss_2eV", S4_SCORE["T_miss"][0], rtol=0.02)
claims.bound("c4_O", S4_SCORE["O"] / OWN["n"][3] - 1, min=-0.2, max=0.2, basis="chosen", note="O atoms at the maximum, DIGITISED; set with the planning value known")
claims.value("c4_slow_S4", SLOW["S4"], rtol=0.01)
claims.value("c4_slow_paper", BARS["slow"][2] / 100, rtol=1e-3)
EVS = (2, 3, 4, 5)
STEP_T = np.array([lab.top(NAMED["S4"], e, steps=True)["T_max"] for e in EVS])
STEP_MISS = STEP_T / BARS["T_max"] - 1
STEP_DX = max(abs(lab.quenched(NAMED["S4"], e, steps=True) - lab.quenched(NAMED["S4"], e)) for e in EVS)
claims.bound("c4_steps_change", STEP_DX, max=1e-3, basis="chosen", note="conversion after the quench, power in steps against constant power, 2 to 5 eV; set with the value known")
claims.count("c4_T_max_steps", np.abs(STEP_MISS[1:]), 0.02, above=False, min_margin=0.02, note="of 3 (3, 4 and 5 eV) within 2 %, DIGITISED, power in steps")
say("""**Power that falls.** The plasma power of Fig. 1(a) falls (the first eV takes <<a:.2f>> ms, the fourth <<b:.2f>> ms). With power that is constant between its marks, 1 eV per interval, in place of constant power over the whole time, the conversions after the quench of Table S4 change by at most
<<c:.2f>> points, and the highest temperature at 2 to 5 eV is <<d:.0f>> to <<e:.0f>> K lower; then <<n:d>> of the three at 3 to 5 eV is within 2 % of the drawn temperature, not <<m:d>>.""",
    a=1e3 * M.FIRST_EV, b=1e3 * (M.HEATING[4] - M.HEATING[3]), c=100 * STEP_DX, d=min(S4_SCORE["T_max"] - STEP_T), e=max(S4_SCORE["T_max"] - STEP_T), n=claims["c4_T_max_steps"], m=claims["c4_T_max"])
TIMES["parcels"] = time.time() - _s

# %%
_s = time.time()


def excess_groups(lab, codes=M.FACTORIAL, extra=None):
    """Excess with pair 2 as printed (smallest) and made to fit (largest) over the combinations of the other pairs."""
    f = M.factorial(lab)
    kept = [f[c] for c in codes if c[1] == "p"]
    rebuilt = [f[c] for c in codes if c[1] != "p"]
    if extra is not None:                                                     # break row: one more set in both groups
        kept, rebuilt = kept + [extra], rebuilt + [extra]
    return kept, rebuilt


KEPT, REBUILT = excess_groups(lab)
OFF = M.off_balance(lab)
OFF_2 = [v for (s, j), v in OFF.items() if j == 2]
OFF_REST = [v for (s, j), v in OFF.items() if j != 2]
SCALED = M.scaled_sets(lab)
SCALED_2EV = M.scaled_sets(lab, eV=2)
FIT = {s: POINT[s]["excess"] for s in SETS}
CASES = [(2, P_LOW), (3, P_LOW), (4, P_LOW), (5, P_LOW), (4, P_HIGH)]
WIDE = {s: [lab.top(NAMED[s], e, p)["excess"] for e, p in CASES] for s in ("S4", *SETS)}
print("excess over equilibrium in points of conversion at 2, 3, 4, 5 eV (100 mbar) and at 4 eV, 1 bar")
for s, v in WIDE.items():
    print(f"{LABEL[s]:<44} " + " ".join(f"{100 * x:+8.2f}" for x in v))
print("\nall 18 combinations of Table S4 (p: both constants as printed; r: recombination kept; f: dissociation kept; order pair 1, 2, 3)")
print("  " + "  ".join(f"{c} {100 * v:+.1f}" for c, v in M.factorial(lab).items()))
claims.bound("c5_printed", min(KEPT), min=0.05, basis="chosen", note="pair 2 as printed, the other pairs in all 6 combinations; set with the planning value known")
claims.bound("c5_rebuilt", max(REBUILT), max=0.005, basis="chosen", note="pair 2 made to fit by either constant, 12 combinations; set with the planning value known")
claims.bound("c5_converse", min(OFF_2), min=0.1, basis="chosen", note="only pair 2 off by 26 in five sets that fit; set with the planning value known")
claims.bound("c5_converse_rest", max(OFF_REST), max=0.05, basis="chosen", note="only pair 1 or pair 3 off by 26; set with the planning value known")
claims.bound("c6_sets", max(FIT.values()), max=0.005, basis="chosen", note="five sets whose pairs fit, 4 eV, 100 mbar; set with the planning value known")
claims.bound("c6_wide", max(max(WIDE[s]) for s in SETS), max=0.005, basis="chosen", note="the same at 2, 3, 5 eV and at 1 bar")
claims.bound("c6_scaled", max(SCALED.values()), max=0.005, basis="chosen", note="27 sets: each pair of GRI-Mech times 0.01, 1 or 100 (4 eV, 100 mbar)")
claims.value("c6_wide_max", max(max(WIDE[s]) for s in SETS), rtol=0.05)
say("""**Pair 2 makes the excess (4 eV, 100 mbar).** With both constants of pair 2 as printed, the maximum lies <<a:.1f>> to <<b:.1f>> points above equilibrium, whatever is done to the other pairs (<<n:d>> combinations). With pair 2 made to
fit by either constant it lies at most <<c:.1f>> point above (<<m:d>> combinations). The reverse test agrees: put only pair 2 out of balance by 26 in the five sets that fit, and the excess
is <<d:.1f>> to <<e:.1f>> points; pair 1 or pair 3 out of balance by the same factor gives at most <<f:.1f>>. In Table S4 the excess goes when N5 is raised <<g:.1f>> times.

**Sets whose pairs fit do not pass equilibrium here.** The five sets stay within <<h:.2f>> points above it at 2 to 5 eV (100 mbar) and at 4 eV and 1 bar. At 4 eV and 100 mbar so do 27 more, made by multiplying each pair of GRI-Mech as a pair by 0.01, 1 or 100
(at most <<i:.2f>> points); at 2 eV one of these passes it by <<w:.1f>> points, against <<j:.1f>> for Table S4. Table S4 passes it in all five cases, by <<j:.1f>> points at 2 eV and <<k:.1f>> at 5 eV.

**The conversion that is left.** After the quench at 4 eV the five sets and Table S4 with pair 2 made to fit give <<o:.1f>> to <<p:.1f>> %; the paper has <<q:.1f>> % (DIGITISED; printed as 81 %), Table S4 in this page's parcel <<r:.1f>> %. The values of the heating
power are not printed; ten times faster or slower heating leaves the excess of Table S4 at <<t:.1f>> and <<u:.1f>> points.""",
    a=100 * min(KEPT), b=100 * max(KEPT), c=100 * max(REBUILT), n=len(KEPT), m=len(REBUILT), d=100 * min(OFF_2), e=100 * max(OFF_2), f=100 * max(OFF_REST), g=lab.balance_factor(),
    h=100 * max(max(WIDE[s]) for s in SETS), i=100 * max(SCALED.values()), j=100 * WIDE["S4"][0], k=100 * WIDE["S4"][3], o=100 * min(v for s, v in QUICK.items() if s != "S4"),
    p=100 * max(v for s, v in QUICK.items() if s != "S4"), q=BARS["quick"][2], r=100 * QUICK["S4"], t=100 * lab.top(NAMED["S4"], time=0.1)["excess"], u=100 * lab.top(NAMED["S4"], time=10.0)["excess"], w=100 * max(SCALED_2EV.values()))
LOW, HIGH = min(v for s, v in QUICK.items() if s != "S4"), max(v for s, v in QUICK.items() if s != "S4")
claims.value("c7_paper", BARS["quick"][2] / 100, rtol=1e-3)
claims.value("c7_equilibrium", EQ[1], rtol=1e-4)
claims.bound("c7_J610_gap", abs(EQ[1] - v610["v_X"] / 100), max=1e-6, basis="tolerance")
claims.value("c7_low", LOW, rtol=2e-3)
claims.value("c7_high", HIGH, rtol=2e-3)
claims.bound("c7_sets_min", min(QUICK[s] for s in ("B1", "CK", "GRI")), min=0.64, basis="chosen", note="window [0.64, 0.69] for three published sets; set with the planning value known")
claims.bound("c7_sets_max", max(QUICK[s] for s in ("B1", "CK", "GRI")), max=0.69, basis="chosen", note="same window")
claims.bound("c7_S4", QUICK["S4"], min=0.75, basis="chosen", note="Table S4 as printed stays near the 81 % of the paper; set with the planning value known")

# %% [markdown]
# **What is left between this page's 77 % and the paper's 81 %.** The table scores readings of what the paper does not print. One reading is inferred here from the paper's
# temperatures: its heated gas gets much hotter at 2 eV than real CO2 would, so its CO2 seems to take up less heat. The paper lists four low vibrational levels of CO2 (Table 1), fewer than real CO2 has.
# The reading moves the heat of CO2 a fixed share, 40 % (set on the temperature at 2 eV), towards that of the listed levels.

# %%
DRAWN_N4 = Spec("S4", scale=(("1r", 0.478),))
READINGS = {"as printed": (NAMED["S4"], 0.0), "N9 with prefactor 3.0e-12": (NAMED["S4_n9"], 0.0), "N4 times 0.478 (as Fig. S2 draws it)": (DRAWN_N4, 0.0),
            "N4 without the factors 7, 3, 12": (Spec("S4", n4_factors=(1, 1, 1, 1)), 0.0), "the factors 7, 3, 12 on N1 too": (Spec("S4", n4_on_n1=True), 0.0),
            "CO2 takes up less heat (inferred)": (NAMED["S4"], 0.4), "the same, and N4 times 0.478": (DRAWN_N4, 0.4)}


def reading(spec, share, keep="pfp"):
    """Scores of one reading, with the excess after pair 2 is made to fit by N5."""
    return M.scored(lab, spec, BARS, share) | {"rebuilt": lab.top(replace(spec, keep=keep), share=share)["excess"]}


SCORES = {k: reading(*v) for k, v in READINGS.items()}
print("reading of Table S4                       after the quench, %, 2 3 4 5 eV    rms   rms slow   T max 2 eV, K   T max 4 eV, K   at the maximum (4 eV): X, %    T, K   ms   excess, points   excess, pair 2 made to fit")
for k, v in SCORES.items():
    print(f"{k:<40} {rounded(v['quick'], '7.1f')} {v['rms']:10.1f} {v['rms_slow']:8.1f} {v['T_max'][0]:14.0f} {v['T_max'][2]:15.0f} {100 * v['X']:29.1f} {v['T']:9.0f} {v['ms']:5.1f} {100 * v['excess']:12.1f} {100 * v['rebuilt']:20.1f}")
print(f"{'paper (DIGITISED)':<40} {rounded(BARS['quick'], '7.1f')} {'':>19} {BARS['T_max'][0]:14.0f} {BARS['T_max'][2]:15.0f} {100 * PAPER[0]:29.1f} {single['T_at_max']:9.0f} {single['time_of_max_after_start']:5.1f}")
BEST = SCORES["the same, and N4 times 0.478"]
_c = OWN["n"] / OWN["n"].sum() * P_LOW / (M.KB * PAPER[2])                            # number densities at the paper's maximum
N4_NO12 = np.divide(*(lab.kinetics(sp).constants(PAPER[2], _c)[1][0] for sp in (Spec("S4", n4_factors=(7, 3, 1, 1)), NAMED["S4"])))
claims.bound("c5_readings_printed", min(v["excess"] for v in SCORES.values()), min=0.05, basis="chosen", note="the verdict on pair 2 under all 7 readings, printed constants")
claims.bound("c5_readings_rebuilt", max(v["rebuilt"] for v in SCORES.values()), max=0.005, basis="chosen", note="the same with pair 2 made to fit")
claims.value("c4_rms_less_heat", BEST["rms"], rtol=0.05)
say("""The verdict does not depend on the reading: the excess stays at <<a:.1f>> to <<b:.1f>> points and pair 2 made to fit takes it below zero in all <<n:d>>. As printed, the highest temperature at 2 eV is <<c:.0f>> % below the drawn one (<<n2:d>> of the three at 3 to 5 eV are within the 2 % that the page had set, the third
is off by <<c5:.1f>> %). With less heat in CO2 and the drawn rate of N4 the bars are met within <<d:.1f>> points (rms, as printed <<e:.1f>>), so these two explain most of the gap between 77 and 81 % in this model. The first is inferred from the temperatures, since the heat capacity is not printed; why Fig. S2 draws N4 at about half
of its table value is not established: leaving out the factor 12 for O2 would lower N4 at the paper's maximum to <<w:.2f>> of its value, so the match with the drawn rate is a fit, not a proof. The factors 7, 3, 12 on N1 too do as well on the bars (<<f:.1f>>) but miss the temperature at 4 eV by <<g:.0f>> K.""",
    a=100 * min(v["excess"] for v in SCORES.values()), b=100 * max(v["excess"] for v in SCORES.values()), n=len(SCORES), c=-100 * S4_SCORE["T_miss"][0], n2=claims["c4_T_max"], c5=100 * S4_SCORE["T_miss"][3],
    d=BEST["rms"], e=S4_SCORE["rms"], f=SCORES["the factors 7, 3, 12 on N1 too"]["rms"], g=BARS["T_max"][2] - SCORES["the factors 7, 3, 12 on N1 too"]["T_max"][2], w=N4_NO12)
TIMES["which pair"] = time.time() - _s

# %% [markdown]
# ### R4. What stays of the paper's advice
#
# The paper's advice for this gas is to cool fast, and to start at the maximum and not at the end of the heating (pp. 18, 29, 38).

# %%
END = {s: lab.quenched(NAMED[s], at="hot") for s in ("S4", *SETS)}
SOME = {s: lab.slow(NAMED[s], c=1e-2) for s in ("S4", *SETS)}
print("conversion, %, 4 eV, 100 mbar                quench at the   quench at the end   slow cooling   cooling with")
print("                                             maximum         of the heating      c = 0.001      c = 0.01")
for s in END:
    print(f"{LABEL[s]:<44} {100 * QUICK[s]:8.1f} {100 * END[s]:16.1f} {100 * SLOW[s]:18.1f} {100 * SOME[s]:14.1f}")
gain = {s: QUICK[s] - END[s] for s in END}
ENDS = {s: np.ptp([lab.slow(NAMED[s], e) for e in (3, 4, 5)]) for s in SETS}
claims.bound("c11_gain", min(gain.values()), min=0.03, basis="chosen", note="quench at the maximum against the end of the heating, six sets; set with the planning value known")
claims.bound("c11_slow", max(SLOW[s] for s in SETS), max=0.12, basis="chosen", note="conversion left after slow cooling, five sets; set with the planning value known")
claims.bound("c11_same_end", max(ENDS.values()), max=1e-3, basis="identity", note="near equilibrium the gas forgets how much energy it got, for any such set of constants")
say("""Both parts stay, with every set. A quench at the maximum gives <<a:.0f>> to <<b:.0f>> points more than at the end of this heating. Slow cooling ruins the result more than in the paper: the five sets whose pairs fit
keep <<c:.0f>> to <<d:.0f>> %, Table S4 here <<e:.0f>> %, the paper 27 to 28 % (p. 32). What shrinks is the gain of moderate cooling, which the paper calls "already significant for moderate cooling" (c = 0.01 against $10^{-3}$) for its Fig. 13, where $c$ holds during the heating too (p. 33): from slow cooling to $c = 0.01$ Table S4 rises to <<f:.0f>> %, the five sets to
<<g:.0f>> to <<h:.0f>> %. (That 3, 4 and 5 eV end at the same value after slow cooling is an identity of such kinetics, not a finding: while the gas is near equilibrium it forgets its history.)""",
    a=100 * min(gain.values()), b=100 * max(gain.values()), c=100 * min(SLOW[s] for s in SETS), d=100 * max(SLOW[s] for s in SETS), e=100 * SLOW["S4"], f=100 * SOME["S4"],
    g=100 * min(SOME[s] for s in SETS), h=100 * max(SOME[s] for s in SETS))

# %% [markdown]
# ### R5. How fast the gas must cool
#
# The paper gives cooling as its constant $c$. Every set starts at its own maximum at 4 eV and 100 mbar.

# %%
_s = time.time()
C90 = {s: lab.c90(NAMED[s], share=SHARE) for s in LABEL}
C80 = {s: lab.c90(NAMED[s], share=0.8) for s in ("S4", *SETS)}
C70 = {s: lab.c90(NAMED[s], share=0.7) for s in ("S4", *SETS)}
B90 = {s: lab.B90(NAMED[s]) for s in LABEL}
B90_BAR = {s: lab.B90(NAMED[s], p=P_HIGH) for s in ("S4", *SETS)}
EQ9 = M.law_rate(lab.thermo, M.Parcel.amounts(*POINT["S4"]["top"][:2]), 3000.0, P_LOW)
print("cooling that keeps nine tenths of the CO      c of Eq. 9   c for eight tenths   c for seven tenths   straight line to 300 K, K/s   the same at 1 bar   ratio")
for s in LABEL:
    print(f"{LABEL[s]:<44} {C90[s]:11.3g} " + (f"{C80[s]:16.3g}" if s in C80 else " " * 16) + (f"{C70[s]:20.3g}" if s in C70 else " " * 20) + f" {B90[s]:24.3g}" + (f" {B90_BAR[s]:22.3g} {B90_BAR[s] / B90[s]:10.0f}" if s in B90_BAR else ""))
OOM = {f: replace(NAMED["GRI"], scale=(("3", f),)) for f in (0.5, 1.0, 2.0, 3.0, 10.0, 30.0, 100.0)}
OOM_C = {f: lab.c90(s) for f, s in OOM.items()}
OOM_70 = {f: lab.c90(OOM[f], share=0.7) for f in (30.0, 100.0)}
KV_PAIR3 = lambda f: replace(NAMED["KV"], scale=(("3", f),))
KV2_C = {share: lab.c90(KV_PAIR3(2.0), share=share) for share in (SHARE, 0.7)}
KV_50 = lab.c90(NAMED["KV"], p=5e3)
PAIR1 = lambda f: lab.c90(replace(NAMED["GRI"], scale=(("1", f),))) / C90["S4"]     # c for nine tenths over that of Table S4
PAIR1_SLOW, PAIR1_TENTH = PAIR1(0.01), PAIR1(0.1)
B90_VARIED = lab.B90(OOM[100.0]), lab.B90(replace(NAMED["GRI"], scale=(("1", 0.1),)))     # K/s of the straight line: pair 3 times 100, pair 1 times 0.1
PUBLISHED = ("GRI", "KV", "B1", "CK")
KEPT_100 = {s: lab.slow(NAMED[s], c=100.0) / POINT[s]["X"] for s in PUBLISHED}
C_HOT = [k / M.conductivity(3000.0) for k in (1.0, 3.0)]                             # effective conductivity of p. 11, W/(m K), over that of gas at 3000 K
KEPT_HOT = [lab.slow(NAMED[s], c=c) / POINT[s]["X"] for s in PUBLISHED for c in C_HOT]
O_LEFT = {s: 1 - POINT[s]["O"] / POINT[s]["X"] for s in SETS}
print("\nGRI-Mech with pair 3 (2 O + M = O2 + M) multiplied:  " + ";  ".join(f"x {f:g}: {100 * lab.quenched(s):.1f} %, c = {OOM_C[f]:.3g}" for f, s in OOM.items()))

grid = np.geomspace(1e-3, 1e3, 13)
fig, ax = plt.subplots(figsize=(7.2, 4.3))
for s in ("S4", "KV", "B1", "GRI", "CK", "S4_rrr"):
    ax.semilogx(grid, [100 * lab.slow(NAMED[s], c=c) / POINT[s]["X"] for c in grid], "-", color=COLOR[s], lw=2 if s == "S4" else 1.4, label=LABEL[s])
    ax.plot(C90[s], 90, "o", color=COLOR[s])
ax.axhline(90, color="k", lw=0.8, ls="--")
ax.axvline(1, color="k", lw=0.8, ls=":")
ax.text(1.1, 8, "c = 1: plain conduction\nin a 7 mm tube", fontsize=8)
ax.set(xlabel="cooling constant c of Eq. 9 after the maximum", ylabel="CO kept, % of the CO at the maximum", ylim=(0, 102), title="4 eV per molecule, 100 mbar (dots: nine tenths kept)")
ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.tight_layout()
plt.show()
FLAT = ("GRI", "CK", "S4_rrr")                       # grid[4] and grid[8] are c = 0.1 and 10
RATIO = {s: C90[s] / C90["S4"] for s in SETS}
UP = {s: B90_BAR[s] / B90[s] for s in SETS}
claims.value("c8_c_S4", C90["S4"], rtol=0.01)
claims.value("c8_c_min", min(C90[s] for s in C90 if s != "S4"), rtol=0.01)
claims.value("c8_c_GRI", C90["GRI"], rtol=0.01)
claims.value("c8_c_max", max(C90.values()), rtol=0.01)
claims.bound("c8_ratio", min(RATIO.values()), min=50, basis="chosen", note="c of five sets that fit over c of Table S4; set with the planning value known")
claims.bound("c9_min", min(B90[s] for s in SETS) / 1e6, min=0.2, basis="chosen", note="million K/s, window [0.2, 2] for a straight line; set with the planning value known")
claims.bound("c9_max", max(B90[s] for s in SETS) / 1e6, max=2, basis="chosen", note="same window")
claims.value("c9_S4", B90["S4"] / 1e6, rtol=0.02)
claims.bound("c10_min", min(UP.values()), min=40, basis="chosen", note="rate at 1 bar over 100 mbar, window [40, 100]; set with the planning value known")
claims.bound("c10_max", max(UP.values()), max=100, basis="chosen", note="same window")
claims.value("c8_OOM10", OOM_C[10.0], rtol=0.02)
claims.value("c8_c_KV2", KV2_C[SHARE], rtol=0.02)
claims.value("c8_pair1_slow", PAIR1_SLOW, rtol=0.03)
claims.value("c8_c_KV_50mbar", KV_50, rtol=0.02)
claims.value("c8_kept100_min", min(KEPT_100.values()), rtol=0.01)
claims.value("c8_kept100_max", max(KEPT_100.values()), rtol=0.01)
RATIO_70 = {s: C70[s] / C70["S4"] for s in SETS}
ALL_RATIOS = ([C90[s] / C90["S4"] for s in SETS] + [C80[s] / C80["S4"] for s in SETS] + list(RATIO_70.values()) + [c / C90["S4"] for c in OOM_C.values()]
              + [KV2_C[SHARE] / C90["S4"], KV2_C[0.7] / C70["S4"]] + [c / C70["S4"] for c in OOM_70.values()])
claims.bound("c8_c70_ratio", min(RATIO_70.values()), min=3, basis="chosen", note="c of the five sets over c of Table S4 for seven tenths; set with the value known")
claims.bound("c8_ratio_all", min(ALL_RATIOS), min=3, basis="chosen", note="smallest c over c of Table S4: five sets at 7, 8, 9 tenths, pair 3 of GRI-Mech times 0.5 to 100, pair 3 of Kotov et al. times 2; each above 1, set with the value known")
say("""**The conversion hardly depends on which set that fits is used. The cooling constant $c$ that is needed does, by a factor of <<z:.0f>>; the cooling rate of a straight line in time differs by a factor of <<z2:.1f>> only.** The constant $c$ must be <<a:.1f>> (Kotov et al.), <<b:.1f>> (van den Bekerom et al.), <<c:.0f>> (GRI-Mech), <<d:.0f>> (Ranzi et al.) or <<e:.0f>> (Table S4, all pairs made
to fit); the printed Table S4 asks for <<f:.3f>>. With only pair 2 of Table S4 made to fit it is <<g:.0f>>. For eight tenths of the CO the order of the sets is the same and
the spread is larger (<<h:.2g>> to <<i:.2g>>, against <<j:.2g>> for the printed Table S4).

For seven tenths the order of the sets is another one and the need is much smaller: <<p7:.3f>> to <<q7:.2f>>, against <<s7:.4f>> for the printed Table S4. The step between the two comes from the O atoms. The sets that fit have <<o1:.3f>> to <<o2:.3f>> O atoms per CO2 fed at the maximum, the printed table <<o3:.3f>>.
If each O atom burns one CO while the gas cools, <<l1:.0f>> to <<l2:.0f>> % of the CO is left, and there the curves of GRI-Mech, Ranzi et al. and Table S4 made to fit are nearly flat: between $c = 0.1$ and $c = 10$ they rise only from <<u:.0f>> to <<v:.0f>> %.
Nine tenths lies above that step, so a small change of the constants moves $c$ a lot.

One reason for the spread is pair 3. The sets of Kotov et al. and GRI-Mech share pairs 1 and 2 at low pressure, but in the first O atoms join faster when the partner is O2 or O, and then fewer O atoms are left to burn CO. Pair 3 of GRI-Mech
times 2, 3 and 10 brings its $c$ from <<c:.0f>> to <<k:.0f>>, <<l:.0f>> and <<m:.1f>>. Van de Steeg et al. (2021, p. 2877) write that published rates of O2 recombination differ by up to four orders of magnitude. Pair 3 times 30 and 100, still inside that spread, gives <<k30:.2f>> and <<k100:.2f>>:
so a smaller $c$ than the lowest of the five sets is possible. With pair 3 of Kotov et al. twice as fast, that set needs <<kv2:.1f>>, and at 50 mbar, with its constants unchanged, <<kv50:.1f>>.
A set that fits can also ask for less than Table S4: GRI-Mech with pair 1 (CO2 + M = CO + O + M) a hundred times slower needs <<p1:.2f>> times the $c$ of Table S4. That is outside the spread of an order of magnitude that van de Steeg et al. give for this constant (p. 2877);
with pair 1 ten times slower the set needs <<p10:.0f>> times the $c$ of Table S4.

The paper itself runs $c$ up to 1000 and calls a rise of the thermal conductivity by a factor 100 through turbulence ($c = 100$) "quite feasible for CO2 at room temperature" (p. 11); it expects $c = 1000$ only upon mixing with a cold gas. All the values above are below that. At $c = 100$ the four published sets keep <<t1:.0f>> to <<t2:.0f>> % of the CO.
That factor rests on an effective conductivity of 1 to 3 W/(m K), estimated at 300 K (p. 11). The gas at 3000 K conducts <<lh:.2f>> W/(m K) by the formula of the paper, so there the same effective conductivity is only $c$ = <<h1:.0f>> to <<h2:.0f>>, and with a constant $c$ of that size the four sets keep <<w1:.0f>> to <<w2:.0f>> %.

For a straight line in time to 300 K the five sets need <<n:.2f>> to <<o:.1f>> million K/s at 100 mbar, the printed Table S4 <<b4:.2f>>. This is of the order of the $10^6$ K/s that Wolf et al. (2020) cite for cooling the products from 3000 K or more to below 2000 K, for which they give no pressure. It is a guide and not a lower limit: GRI-Mech with pair 3 a hundred times faster needs <<b5:.2f>> and with pair 1 ten times slower <<b6:.2f>> million K/s. That number belongs to the straight line: cooling by Eq. 9 is fast first and slow later. As a guide, Eq. 9 with
$c = 1$ cools the gas of 3000 K at <<q:.1f>> million K/s (no reaction). At 1 bar the straight line must be <<r:.0f>> to <<t:.0f>> times steeper than at 100 mbar, so that comparison holds at 100 mbar only.""",
    z=max(C90[s] for s in SETS) / min(C90[s] for s in SETS), z2=max(B90[s] for s in SETS) / min(B90[s] for s in SETS), b4=B90["S4"] / 1e6, b5=B90_VARIED[0] / 1e6, b6=B90_VARIED[1] / 1e6, a=C90["KV"], b=C90["B1"], c=C90["GRI"], d=C90["CK"], e=C90["S4_rrr"], f=C90["S4"], g=C90["S4_N5new"], h=min(C80[s] for s in SETS), i=max(C80[s] for s in SETS), j=C80["S4"],
    k=OOM_C[2.0], l=OOM_C[3.0], m=OOM_C[10.0], n=min(B90[s] for s in SETS) / 1e6, o=max(B90[s] for s in SETS) / 1e6, q=EQ9 / 1e6, r=min(UP.values()), t=max(UP.values()),
    u=min(100 * lab.slow(NAMED[s], c=grid[4]) / POINT[s]["X"] for s in FLAT), v=max(100 * lab.slow(NAMED[s], c=grid[8]) / POINT[s]["X"] for s in FLAT),
    p7=min(C70[s] for s in SETS), q7=max(C70[s] for s in SETS), s7=C70["S4"], o1=min(POINT[s]["O"] for s in SETS), o2=max(POINT[s]["O"] for s in SETS), o3=POINT["S4"]["O"],
    l1=100 * min(O_LEFT.values()), l2=100 * max(O_LEFT.values()), k30=OOM_C[30.0], k100=OOM_C[100.0], kv2=KV2_C[SHARE], kv50=KV_50, p1=PAIR1_SLOW, p10=PAIR1_TENTH, lh=M.conductivity(3000.0), h1=C_HOT[0], h2=C_HOT[1], w1=100 * min(KEPT_HOT), w2=100 * max(KEPT_HOT), t1=100 * min(KEPT_100.values()), t2=100 * max(KEPT_100.values()))
TIMES["cooling"] = time.time() - _s

# %% [markdown]
# ### R6. A hot core that mixes with cold gas (pymrm)
#
# This is a short reduced form of the ring model of Wolf et al. (2020), with the rate sets of this page; Kotov et al. (2023) solve the same transport problem with heating and compare it with measurements. In such discharges only a core is hot. The core starts at the 4 eV equilibrium,
# carries 1/25 of the gas (tube radius five times the core radius), and is followed for 100 s in the mixed gas. All conditions are CHOSEN. The cooling rate is now a result.

# %%
_s = time.time()
RUNS = {(s, r, p): lab.core(NAMED[s], CoreSpec(r, p)) for s in SETS for r, p in ((1e-3, P_LOW), (3e-3, P_LOW), (1e-2, P_LOW), (3e-3, P_HIGH))}
print("share of the CO kept                          100 mbar: 1 mm    3 mm   10 mm    1 bar: 3 mm   | axis from 2500 to 1500 K at 100 mbar, K/s: 1, 3, 10 mm")
for s in SETS:
    v = [RUNS[s, r, P_LOW] for r in CORES]
    print(f"{LABEL[s]:<44} {v[0]['kept']:13.3f} {v[1]['kept']:8.3f} {v[2]['kept']:7.3f} {RUNS[s, 3e-3, P_HIGH]['kept']:13.3f}   | " + "  ".join(f"{M.axis_rate(q):.2g}" for q in v))
FIFTH = {s: lab.core(NAMED[s], CoreSpec(3e-3, ratio=5**0.5, hold=10.0)) for s in SETS}
print("\na fifth of the gas hot, 3 mm, 100 mbar: CO kept after 0.1, 1 and 10 s in the mixed gas, and its temperature at the end")
for s, q in FIFTH.items():
    print(f"{LABEL[s]:<44} {M.in_mixed_gas(q, 0.1):8.3f} {M.in_mixed_gas(q, 1.0):7.3f} {q['kept']:7.3f} {q['T_axis'][-1]:8.0f} K")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
for p, ls in ((P_LOW, "-"), (P_HIGH, "--")):
    q = RUNS["GRI", 3e-3, p]
    a1.semilogx(1e3 * q["t"][1:], q["T_axis"][1:], ls, color=COLOR["GRI"], label=f"GRI-Mech 3.0, {p / 100:.0f} mbar")
    for s in ("GRI", "B1", "S4_rrr"):
        q = RUNS[s, 3e-3, p]
        a2.semilogx(1e3 * q["t"][1:], 100 * q["path"][1:], ls, color=COLOR[s], label=f"{LABEL[s]}, {p / 100:.0f} mbar")
a1.set(xlabel="time on the axis, ms", ylabel="temperature on the axis, K", title="core of 3 mm radius", xlim=(1e-2, 1e4))
a2.set(xlabel="time on the axis, ms", ylabel="CO in the tube, % of the start", ylim=(0, 102), title="core of 3 mm radius", xlim=(1e-2, 1e4))
a1.legend(fontsize=8)
a2.legend(fontsize=7)
fig.tight_layout()
plt.show()


def core_window(sets=("B1", "CK", "GRI", "S4_rrr"), radii=CORES, high=P_HIGH, **changed):
    """Smallest and largest share of CO kept at 100 mbar, and the smallest loss by going to 1 bar at 3 mm."""
    k = [lab.core(NAMED[s], CoreSpec(r, P_LOW, **changed))["kept"] for s in sets for r in radii]
    d = [lab.core(NAMED[s], CoreSpec(3e-3, P_LOW))["kept"] - lab.core(NAMED[s], CoreSpec(3e-3, high))["kept"] for s in sets]
    return min(k), max(k), min(d)


def rate_fall(spec=NAMED["B1"], **changed):
    """Axis cooling rate at 100 mbar over that at 1 bar, core of 1 mm, constants of van den Bekerom et al. unless ``spec`` says otherwise."""
    return M.axis_rate(lab.core(spec, CoreSpec(1e-3, P_LOW, **changed))) / M.axis_rate(lab.core(spec, CoreSpec(1e-3, P_HIGH, **changed)))


CORE = core_window()
FALL = rate_fall()
FALL_INERT = rate_fall(Spec("S4", scale=(("1", 0.0), ("2", 0.0), ("3", 0.0))))                 # no reactions: conduction alone
late = {s: 1 - q["kept"] / M.in_mixed_gas(q, 0.1) for s, q in FIFTH.items()}
claims.bound("c12_min", CORE[0], min=0.70, basis="chosen", note="12 runs, window [0.70, 0.95]; set with the planning value known")
claims.bound("c12_max", CORE[1], max=0.95, basis="chosen", note="same window")
claims.bound("c12_pressure", CORE[2], min=0.05, basis="chosen", note="share kept less at 1 bar, 3 mm, four sets; set with the planning value known")
claims.bound("c13_fall", FALL, min=10, max=40, basis="chosen", note="a slower diffusivity per volume at higher pressure must slow the cooling; catches a unit error of the ring equation")
claims.value("c12_fifth_B1", FIFTH["B1"]["kept"], rtol=0.02)
OTHERS = [q["kept"] for s, q in FIFTH.items() if s != "B1"]
claims.value("c12_fifth_min", min(OTHERS), rtol=0.02)
claims.value("c12_fifth_max", max(OTHERS), rtol=0.02)
claims.bound("c12_fifth_rest", max(v for s, v in late.items() if s != "B1"), max=0.12, basis="chosen", note="share of the CO of 0.1 s lost by 10 s, four sets; set with the planning value known")
say("""At 100 mbar a core of 1 to 10 mm keeps <<a:.0f>> to <<b:.0f>> % of its CO with the sets of van den Bekerom et al., Ranzi et al., GRI-Mech and Table S4 made to fit (Kotov et al. up to <<c:.0f>> %). At 1 bar and 3 mm each set keeps less, by <<d:.0f>> to <<e:.0f>> points. The axis then cools <<f:.0f>> times more slowly (1 mm, van den Bekerom et al.): without reactions <<w:.0f>> times,
because at ten times the density the same conduction has more gas to cool; the rest is heat set free by CO that burns.

**Whether a warm mixture keeps its CO depends on the rate set.** With a fifth of the gas hot, the share of the example in `J6.10`, the mixture is at <<t1:.0f>> to <<t2:.0f>> K after 10 s. With the constants of van den Bekerom et al. the CO goes on burning: <<g:.0f>> % is left after 1 s and <<h:.0f>> % after 10 s. These constants were taken from den Harder and Butylkin, and van de Steeg et al. (2021, p. 2880) write that the rates of the Butylkin set overestimate CO production. With the other four sets <<k1:.0f>> to <<k2:.0f>> % is left after 10 s, and at most
<<i:.0f>> % of it is lost between 0.1 and 10 s. That example of `J6.10` follows a gas that is always at equilibrium, the limit of infinitely fast reactions.""",
    a=100 * CORE[0], b=100 * CORE[1], c=100 * max(RUNS["KV", r, P_LOW]["kept"] for r in CORES), d=100 * min(RUNS[s, 3e-3, P_LOW]["kept"] - RUNS[s, 3e-3, P_HIGH]["kept"] for s in SETS),
    e=100 * max(RUNS[s, 3e-3, P_LOW]["kept"] - RUNS[s, 3e-3, P_HIGH]["kept"] for s in SETS), f=FALL, g=100 * M.in_mixed_gas(FIFTH["B1"], 1.0), h=100 * FIFTH["B1"]["kept"], i=100 * max(v for s, v in late.items() if s != "B1"),
    t1=min(q["T_axis"][-1] for q in FIFTH.values()), t2=max(q["T_axis"][-1] for q in FIFTH.values()), w=FALL_INERT,
    k1=100 * min(OTHERS), k2=100 * max(OTHERS))
TIMES["cores"] = time.time() - _s

# %% [markdown]
# ## Validation
#
# - **Check values.** All rows of `check_values.csv` are met before the first result. The parcel rows come from another formulation (three reaction extents, Radau). The rows `GRI_*` and `KV_*` come from a code
#   with the thermodynamic data of Ranzi et al., so this page evaluates them with those data; the six `*_c90` rows come from that code too and are evaluated here with the NASA data of `J6.10`, within the tolerance of each row. The rows named `core` come from a method of lines with
#   SciPy on the same rings; both are extrapolated from two grids (the page: $m$ = 1 and 2, second order) to rings of zero width, and the page's gap to the SciPy route is checked for all 20 rows against the tolerance of each row (two rows at 1 bar with 300 steps).
#   They test the solution of the ring equation, not the equation.
# - **The ring equation itself** is tested by its response to pressure (R6): with $dt = dZ/c_C$ in place of $dt = c_C\,dZ$ the axis would cool faster at the higher pressure.
# - Orders in space and time, the enthalpy balance, and a run without reactions follow. $m$ sets the grid: $10m$ rings in the core and $15m$ outside.

# %%
_s = time.time()
WIDE_CORE = CoreSpec(1e-2)
GRIDS, STEPS = (1, 2, 4), (75, 150, 300)


def orders(name, **changed):
    """Self-convergence of the CO kept in space and in time, 10 mm core."""
    core = replace(WIDE_CORE, **changed)
    return M.ladder(lab, name, core, "m", GRIDS), M.ladder(lab, name, replace(core, m=1), "steps", STEPS)


def core_gap(**changed):
    """Largest relative gap of the core rows to the SciPy route, over the tolerance of each row."""
    ref = load_data("check_values.csv", page=PAGE).set_index("name")
    out = []
    for s, r, p in M.CORE_ROWS:
        row = ref.loc[f"{s}_core_{r * 1e3:g}mm_{p / 100:g}mbar_kept"]
        if not changed or (s, r, p) == ("B1", 3e-3, 1e4):
            out.append(abs(M.without_grid_error(lab, NAMED[s], CoreSpec(r, p, **changed), (s, r, p) in M.FINE_ROWS) / row["value"] - 1) / row["rtol"])
    return max(out)


ORD = {s: orders(NAMED[s]) for s in ("CK", "S4")}
INERT = Spec("S4", scale=(("1", 0.0), ("2", 0.0), ("3", 0.0)))
QUIET = M.ladder(lab, INERT, replace(WIDE_CORE, m=1), "steps", STEPS)
FLOOR = 2 * max(STEPS) * 1e-9                       # every stage stops at a Newton step below 1e-9
HEAT = lab.core(NAMED["B1"], WIDE_CORE)
STATE = M.Core(lab.kinetics("B1"), CoreSpec(3e-3))


def jacobian_error(leak=0.0):
    """Mismatch of the ring Jacobian with central differences at a smoothed start (a wrong term is left out when ``leak`` is set)."""
    core = M.Core(lab.kinetics("B1"), CoreSpec(3e-3, leak=leak))
    u = core.start.copy()
    for _ in range(3):
        u[1:-1] = 0.25 * u[:-2] + 0.5 * u[1:-1] + 0.25 * u[2:]
    core.T = np.full(len(u), 1500.0)
    return check_jacobian(lambda v: core.balance(v.reshape(core.shape)), u.ravel())["max_rel_error"]


for s, (space, march) in ORD.items():
    print(f"{LABEL[s]}, 10 mm: m = 1, 2, 4: " + ", ".join(f"{v:.6f}" for v in space["kept"]) + f", order {space['order']:.2f};  75, 150, 300 steps: "
          + ", ".join(f"{v:.6f}" for v in march["kept"]) + f", order {march['order']:.2f}")
print(f"without reactions the CO kept is 1 (here {QUIET['kept'][-1] - 1:.1e} off)")
for s, (space, march) in ORD.items():
    claims.bound(f"c14_space_{s}", space["order"], min=1.4, max=2.4, basis="theory", note="second order")
    claims.bound(f"c14_time_{s}", march["order"], min=1.7, max=2.3, basis="theory", note="second order")
claims.bound("c14_above_floor", min(q["change"] for pair in ORD.values() for q in pair) / FLOOR, min=10, basis="tolerance", note="smallest change of a ladder over the sum of all Newton tolerances")
claims.bound("c15_gap", core_gap(), max=1, basis="chosen", note="ring model against the SciPy route, 20 rows, gap over the tolerance of each row, both extrapolated from two grids")
claims.bound("c17_heat", abs(HEAT["heat"]), max=1e-10, basis="identity", note="enthalpy in the tube is constant in flux form")
claims.bound("c17_atoms", HEAT["atoms"], max=1e-10, basis="identity", structural=True, note="C and O are constant in every ring by construction (Lewis number 1), no row can move it")
claims.bound("x_jacobian", jacobian_error(), max=1e-4, basis="tolerance")
claims.bound("x_kotov_units", max(abs(v - 1) for v in conversion.values()), max=6e-3, basis="tolerance", note="GRI-Mech constants converted here against those printed in SI by Kotov et al., at 3000 K; they rounded the activation temperatures")
TIMES["validation"] = time.time() - _s

# %%
# Break table: each row changes one input of the function behind a claim and must make that claim fail.
_s = time.time()
RAISED = Spec("S4", scale=(("2r", 1.23e-18 / 3.99e-20),))
HALF = replace(NAMED["GRI"], scale=(("2r", 0.5),))
B1_SCORE = M.scored(lab, NAMED["B1"], BARS)
g_kept, g_rebuilt = excess_groups(lab, extra=lab.top(HALF)["excess"])
two = M.off_balance(lab, 2.0, (2,))
edge = {s: orders(NAMED[s], edge=1)[0] for s in ("CK", "S4")}
euler = {s: M.ladder(lab, NAMED[s], replace(WIDE_CORE, m=1, euler=True), "steps", STEPS) for s in ("CK", "S4")}
slab = core_window(sets=("B1",), radii=(3e-3,), nu=0)
hot_ten = {s: lab.quenched(NAMED[s], time=10.0) - lab.quenched(NAMED[s], time=10.0, at="hot") for s in ("B1", "CK")}
ROWS = [
    ("N5 with the prefactor of van den Bekerom et al. (1.23e-18)", {
        "c1_rho2_3000": lambda: lab.kinetics(RAISED).ratios(3000)[1, 0], "c1_rho2_min": lambda: min(lab.kinetics(RAISED).ratios(T)[1, 0] for T in (2000, 3000, 4000)),
        "c7_low": lambda: lab.quenched(RAISED), "c7_sets_min": lambda: lab.quenched(RAISED), "c7_S4": lambda: lab.quenched(RAISED)}),
    ("Table S4 in place of the table of van den Bekerom et al.", {
        "c2_pairs_min": lambda: M.printed_pairs(lab, "S4", np.linspace(1500, 4000, 251)).min(), "c2_pairs_max": lambda: M.printed_pairs(lab, "S4", np.linspace(1500, 4000, 251)).max()}),
    ("ten times more O atoms in the paper's state", {"c3_pair2": lambda: own_state(10.0)["Q"][1], "c3_pair3": lambda: own_state(10.0)["Q"][2]}),
    ("drawn rate of N4 taken for that of N5", {"c3_drawn_rates": lambda: own_state(back="rate_N4_over_beta_at_max")["drawn"]}),
    ("constants of van den Bekerom et al. for Table S4", {
        "c4_rms": lambda: B1_SCORE["rms"], "c4_T_max": lambda: int(np.sum(np.abs(B1_SCORE["T_miss"][1:]) < 0.02)), "c4_O": lambda: B1_SCORE["O"] / OWN["n"][3] - 1}),
    ("heating ten times slower, power in steps against constant power (sensitivity)", {"c4_steps_change": lambda: max(abs(lab.quenched(NAMED["S4"], e, time=10.0, steps=True) - lab.quenched(NAMED["S4"], e, time=10.0)) for e in EVS)}),
    ("constants of van den Bekerom et al. for Table S4, power in steps", {"c4_T_max_steps": lambda: int(np.sum(np.abs(np.array([lab.top(NAMED["B1"], e, steps=True)["T_max"] for e in EVS[1:]]) / BARS["T_max"][1:] - 1) < 0.02))}),
    ("quenched bar read for the bar after slow cooling", {"c4_slow_paper": lambda: BARS["quick"][2] / 100}),
    ("constants of van den Bekerom et al. for the slowly cooled parcel", {"c4_slow_S4": lambda: SLOW["B1"]}),
    ("CO2 that takes up less heat", {"c4_T_miss_2eV": lambda: SCORES["CO2 takes up less heat (inferred)"]["T_miss"][0]}),
    ("real heat of CO2 in the reading with less heat", {"c4_rms_less_heat": lambda: SCORES["N4 times 0.478 (as Fig. S2 draws it)"]["rms"]}),
    ("GRI-Mech with N5 halved counted in both groups", {"c5_printed": lambda: min(g_kept), "c5_rebuilt": lambda: max(g_rebuilt)}),
    ("pair 2 off by 2 in place of 26", {"c5_converse": lambda: min(two.values())}),
    ("pair 2 counted among the other pairs", {"c5_converse_rest": lambda: max(M.off_balance(lab, pairs=(1, 2, 3)).values())}),
    ("pair 2 made to fit in the readings called printed", {"c5_readings_printed": lambda: min(reading(*v, keep="pfp")["rebuilt"] for v in READINGS.values())}),
    ("pair 2 left as printed in the readings called made to fit", {"c5_readings_rebuilt": lambda: max(reading(*v, keep="ppp")["rebuilt"] for v in READINGS.values())}),
    ("Table S4 counted among the sets whose pairs fit", {
        "c6_sets": lambda: POINT["S4"]["excess"], "c6_wide": lambda: max(WIDE["S4"]), "c6_wide_max": lambda: max(WIDE["S4"]),
        "c8_c70_ratio": lambda: C70["S4"] / C70["S4"], "c8_ratio_all": lambda: C70["S4"] / C70["S4"], "c6_scaled": lambda: max(M.scaled_sets(lab, "S4", (1.0, 100.0)).values()),
        "c7_high": lambda: QUICK["S4"], "c7_sets_max": lambda: QUICK["S4"], "c8_ratio": lambda: C90["S4"] / C90["S4"], "c9_min": lambda: B90["S4"] / 1e6, "c10_min": lambda: B90_BAR["S4"] / B90["S4"],
        "c11_slow": lambda: SLOW["S4"]}),
    ("bar at 5 eV read for 4 eV", {"c7_paper": lambda: BARS["quick"][3] / 100}),
    ("equilibrium at 1 bar in place of 100 mbar", {"c7_equilibrium": lambda: lab.thermo.at_energy(4, P_HIGH)[0][1], "c7_J610_gap": lambda: abs(lab.thermo.at_energy(4, P_HIGH)[0][1] - v610["v_X"] / 100)}),
    ("eight tenths of the CO kept in place of nine", {"c8_c_S4": lambda: C80["S4"], "c8_c_min": lambda: C80["KV"], "c8_c_GRI": lambda: C80["GRI"], "c8_c_max": lambda: C80["S4_rrr"]}),
    ("pair 3 of GRI-Mech times 3 in place of 10", {"c8_OOM10": lambda: OOM_C[3.0]}),
    ("pair 1 of GRI-Mech times 0.1 in place of 0.01 (sensitivity)", {"c8_pair1_slow": lambda: PAIR1(0.1)}),
    ("pair 3 of Kotov et al. times 3 in place of 2 (sensitivity)", {"c8_c_KV2": lambda: lab.c90(KV_PAIR3(3.0))}),
    ("100 mbar in place of 50 mbar for Kotov et al.", {"c8_c_KV_50mbar": lambda: C90["KV"]}),
    ("c = 10 in place of c = 100 for the share kept", {"c8_kept100_min": lambda: min(lab.slow(NAMED[s], c=10.0) / POINT[s]["X"] for s in PUBLISHED),
                                                   "c8_kept100_max": lambda: max(lab.slow(NAMED[s], c=10.0) / POINT[s]["X"] for s in PUBLISHED)}),
    ("only pair 1 of Table S4 made to fit", {"c8_ratio": lambda: lab.c90(NAMED["S4_N1new"]) / C90["S4"]}),
    ("rates at 1 bar for those at 100 mbar", {"c9_max": lambda: max(B90_BAR[s] for s in SETS) / 1e6, "c9_S4": lambda: B90_BAR["S4"] / 1e6}),
    ("0.3 bar in place of 1 bar", {"c10_min": lambda: lab.B90(NAMED["B1"], p=3e4) / B90["B1"]}),
    ("2 bar in place of 1 bar", {"c10_max": lambda: lab.B90(NAMED["B1"], p=2e5) / B90["B1"]}),
    ("heating ten times slower", {"c11_gain": lambda: min(hot_ten.values())}),
    ("cooling with c = 0.01 called slow", {"c11_slow": lambda: max(SOME[s] for s in SETS)}),
    ("cooling with c = 1 called slow", {"c11_same_end": lambda: np.ptp([lab.slow(NAMED["B1"], e, c=1.0) for e in (3, 4, 5)])}),
    ("slab in place of a cylinder", {"c12_min": lambda: slab[0]}),
    ("Table S4 as printed in the ring model", {"c12_max": lambda: core_window(sets=("S4",), radii=(1e-2,))[1]}),
    ("100 mbar called 1 bar in the ring model", {"c12_pressure": lambda: core_window(sets=("B1",), high=P_LOW)[2]}),
    ("dt = dZ / c_C in the ring equation", {"c13_fall": lambda: rate_fall(swapped=True)}),
    ("1/25 of the gas hot in place of a fifth", {"c12_fifth_B1": lambda: RUNS["B1", 3e-3, P_LOW]["kept"],
                                               "c12_fifth_min": lambda: min(RUNS[s, 3e-3, P_LOW]["kept"] for s in SETS if s != "B1"), "c12_fifth_max": lambda: max(RUNS[s, 3e-3, P_LOW]["kept"] for s in SETS if s != "B1")}),
    ("the set of van den Bekerom et al. counted with the other four", {"c12_fifth_rest": lambda: late["B1"]}),
    ("core one ring too small", {f"c14_space_{s}": (lambda s=s: edge[s]["order"]) for s in edge}),
    ("backward Euler", {f"c14_time_{s}": (lambda s=s: euler[s]["order"]) for s in euler}),
    ("ladder of a run without reactions", {"c14_above_floor": lambda: QUIET["change"] / FLOOR}),
    ("diffusivity doubled in the pymrm route only", {"c15_gap": lambda: core_gap(gamma=2.0)}),
    ("1 % of the flux lost at the edge of the core", {"c17_heat": lambda: abs(lab.core(NAMED["B1"], replace(WIDE_CORE, leak=0.01))["heat"])}),
    ("a leak of 1 % left out of the Jacobian", {"x_jacobian": lambda: jacobian_error(0.01)}),
    ("activation temperatures of N2 and N5 of Koelman et al. exchanged", {
        f"c2_koelman_{c}": (lambda k=k: koelman(E_of=lambda d: "r" if d == "f" else "f")[k]) for c, k in (("off", "off"), ("n2", "n2_3000"), ("n5", "n5_3000"))}),
    ("GRI-Mech constants 1 % off", {"x_kotov_units": lambda: max(abs(1.01 * v - 1) for v in conversion.values())}),
]


def brief(x):
    """Three digits; round-off differs between machines and is marked as this run's."""
    return f"{x:.3g}" if abs(x) > 1e-7 else f"(here {x:.0e})"


claims.define_rows([label for label, _ in ROWS])
print(f"{'injected defect':<66} claim: value on the page -> with the defect")
for label, targets in ROWS:
    shown = []
    for name, broken in targets.items():
        x = float(broken()) if name not in ("c4_T_max", "c4_T_max_steps") else broken()
        caught = claims.breaks(label, name, x)
        shown.append(f"{name}: {brief(claims[name])} -> {brief(x)}" + ("" if caught else " (not caught)"))
    print(f"{label:<66} " + "; ".join(shown))
TIMES["break table"] = time.time() - _s

# %%
# The numbers typed in the opening, tied to the claims behind them.
for words, name in (("81 %", "c7_paper"), ("69 %", "c7_equilibrium"), ("77 %", "c7_S4"), ("59 %", "c7_low"), ("68 %", "c7_high")):
    claims.says(words, name)
print(f"run time (here {time.time() - T_START:.0f} s: " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **How the thresholds were set.** All windows were fixed before this page was run, but by somebody who had planning values from an independent code. They mark how far a verdict
# is from turning over; they are not blind predictions. One rule was missed as set: the highest temperature within 2 % at 3, 4 and 5 eV (the claim `c4_T_max` counts the ones that pass).
#
# **What the page does not claim.** That real CO2, or an experiment, ends at 65 to 68 %. Whether N2, N5 or both are off, or why. Why pair 3 does not fit. That one of the sets is right: at 3000 K their N5 differ by more than a
# factor of five. Whether heated gas and plasma behave alike. That oxygen atoms cannot add CO during cooling when the gas starts hotter or with excited vibrations. That a ring model without heating,
# turbulence and wall is a reactor.

# %% [markdown]
# ## What pymrm adds
#
# To the finding, nothing: the closed parcel is an ordinary differential equation, solved with SciPy, and the test of the constants is a formula. pymrm carries the short ring model of R6 (`construct_grad`, `construct_div`,
# `construct_coefficient_matrix`, `newton`), a reduced form of the model that Wolf et al. (2020) published, with the finite-rate chemistry of several sets solved implicitly in every ring. Its checks
# (`find_roots`, `observed_orders`, `check_jacobian`) are used throughout.

# %% [markdown]
# ## Reuse
#
# **In practice.** Before you use a table of rate constants near equilibrium, divide the two constants of each reaction by each other and compare with the equilibrium constant. If your question is how fast to cool, run several sets that
# fit: here they agree on the conversion within a few points and differ by a factor of about 40 in $c$ and of 2.4 in K/s on a straight line (nine tenths of the CO, 4 eV per molecule, 100 mbar). Which set asks for the fastest cooling changes with the
# conditions, as the last lines of the cell below show, so no set is the safe one.
#
# - **`pair_ratio(kf, kr, T, thermo, reaction)`** does the test for any reaction among CO2, CO, O2 and O. Constants are in m, s and molecules. It stops for a temperature outside the data or a
#   reaction that does not keep the atoms, and warns when the ratio is beyond 1000 either way: wrong units, forward and reverse exchanged, or a pair that really does not fit. An exchange in a reaction with $K$ near 1 cannot be seen.
# - **`needed_cooling(lab, share, eV, p)`** gives $c$ of Eq. 9 and the straight-line rate that keep a wanted share of the CO, for each set. Use the spread, not one value. $c$ belongs to a tube of 7 mm radius: for another radius $R_2$ use
#   $c\,(R_2/7\,\mathrm{mm})^2$. It takes 2 to 5 eV and 50 mbar to 1.2 bar; the heating time is that of the paper at 100 mbar at every pressure. A share that is kept without extra cooling, or cannot be kept with $c = 3000$, stops it. One set that stops, stops the call: ask for a smaller share or for fewer sets.
# - **`Core(kinetics, CoreSpec(radius, p, ratio, hold))`** follows a hot core in cold gas. A diffusivity $f$ times larger (turbulence) is the same as a core $\sqrt f$ times smaller.
#
# The cell shows both functions on inputs that the page does not use elsewhere.

# %%
arrhenius = lambda A, b, E: (lambda T: A * T**b * np.exp(-E / T))
# O2 + O = 3 O: dissociation from Kotov et al. (row 6, Baulch et al. 1976), recombination from van den Bekerom et al. (row 14)
T3 = np.array([2000.0, 3000.0, 4000.0])
mixed = M.pair_ratio(arrhenius(5.8120e-5, -2.5, 59380.0), arrhenius(2.19e-45, 0.0, -0.20 * M.QE / M.KB), T3, lab.thermo, (0, 0, -1, 2))
print("O2 + O = 3 O, two constants from two tables, ratio over K at 2000, 3000, 4000 K:", rounded(mixed, ".2f"))
for energy, pressure, share in ((3.5, 3e4, 0.7),):
    need = M.needed_cooling(lab, share, energy, pressure)
    print(f"{energy} eV, {pressure / 100:.0f} mbar, {100 * share:.0f} % of the CO kept: " + ";  ".join(f"{LABEL[s]}: c = {c:.2g}, {b:.1e} K/s" for s, (c, b) in need.items()))
try:
    M.needed_cooling(lab, 0.9, 4.0, 1e5)
except ValueError as stop:
    print("4 eV, 1000 mbar, 90 % of the CO kept: stops with:", stop)

# %% [markdown]
# **Related pages:** `J6.10` (the equilibrium limit of heated CO2 and part-heated gas), `B3.7` (rate constants of a stiff scheme), `J7.1` (another route to split CO2 and water with heat).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

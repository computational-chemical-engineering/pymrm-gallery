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
# title: "Aerts et al. (2015): conversion in a reduced CO2 plasma chemistry depends on the gas temperature"
# description: "Seventeen reactions for CO2 splitting in a dielectric barrier discharge, run pulse by pulse from the printed constants: the gas temperature and the source of one rate constant set where the conversion stops."
# categories: [sec:J, struct:S1, struct:S4, tier:T2, data:tier4]
# date: 2026-12-28
# ---
#
# # Aerts et al. (2015): conversion in a reduced CO2 plasma chemistry depends on the gas temperature
#
# **Catalog ID:** `J6.3` · **Structures:** `S1`, `S4` · **Tier:** T2
#
# **In the reduced chemistry of Aerts et al. (2015) for splitting CO2 in a dielectric barrier discharge (DBD: many short sparks between two electrodes, at least one of them insulated), the gas temperature is an input as important as the energy.**
# At the same energy per molecule its 17 reactions convert 11.6 % of the CO2 at 300 K and 8.8 % at 400 K at a model energy input (plasma energy per volume of gas) of 129 J/cm3, and 46 and 21 % at 990 J/cm3 (18 and 141 J/cm3 on the axis of the measurements, which the paper multiplies by 7).
# With still more energy the conversion stops, at about 54 and 21 %, because the O atoms made from O2 either end in O2, through ozone, or burn CO, in a proportion set by the constants of O + O2 + M (k14) and O + CO + M (k16), where M, the third body, is any molecule that takes up the heat of the reaction.
# Papers of the same group print different values of k16, and that alone moves the stop at 400 K from 34 to 8 %.
# The paper advises the set only up to 15 % conversion, but at the energy where the 400 K run gets there the 300 K run already has 1.5 times as much: state the temperature and the source of k16 with every result.
#
# This holds for the constants printed in 2015, at 1 atm, with the electron constants (k1 to k6) the same at both temperatures and with the dose of a pulse constant after the first 5 s. With the
# constants of the group's 2012 paper the two temperatures give nearly the same conversion at 129 J/cm3 (section R4). The paper itself says that a higher gas temperature speeds up the back reaction of CO and that
# three-body constants differ between publications (PDF p. 8); the numbers are this page's.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J6.3-aerts-dbd-co2-gas-temperature"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, NumJac, newton and checks.find_roots for the gap.
import re
import time
import warnings
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.interpolate import PchipInterpolator
from pymrm import checks
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
BLUE, RED, GREY = "#1f5fa8", "#c0392b", "#555555"


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    display(Markdown(re.sub(r"<<([^<>:]+):([^<>]+)>>", lambda m: format(v[m.group(1)], m.group(2)), text)))


# %% [markdown]
# ## Background
#
# In a dielectric barrier discharge the gas flows through a narrow gap between two electrodes, and an insulating wall (the dielectric) cuts every spark off after some tens of nanoseconds. The
# sparks are called pulses here. Electrons in a pulse split CO2; between the pulses, for milliseconds, the fragments react with each other. Aerts, Somers and Bogaerts measured the conversion in such a reactor and
# computed it with a chemistry of 501 reactions. They then cut the chemistry down to 17 reactions, which "can be very useful for more time-consuming 2D or 3D plasma
# models of CO2 splitting" (PDF p. 16).
#
# Whoever takes the 17 reactions over must choose a gas temperature, because five of the constants depend on it. This page asks which inputs must be fixed before a conversion computed with this set
# means anything.
#
# What the papers print about the temperature:
#
# - The 2015 paper prints no temperature and no pressure for its own runs. It says that "the gas temperature remains close to room temperature" and that the back reaction O + CO + M "will be less important" for that reason, "at least for not too long residence times" (PDF p. 8), and refers to a paper of 2012 for the
#   equations and the chemistry (PDF p. 16).
# - That paper (Aerts, Martens and Bogaerts 2012, p. 23258) writes: "It should be mentioned that gas heating was not calculated explicitly in the model, but a gas temperature of 400 K was assumed. We know from
#   experiments that the bulk gas temperature does not rise significantly, i.e., the gas at the outlet is still more or less at room temperature. There could be local heating during one single microdischarge. However, we
#   expect that the influence on the chemistry is quite small, as it does not influence the electron impact reactions, which are found to be the most important reactions during the microdischarge pulse (see below)."

# %% [markdown]
# ## The published model
#
# Table 1 (PDF p. 9), in cm3/s for two bodies and cm6/s for three; e is an electron, T in K:
#
# | no | reaction | constant | no | reaction | constant |
# |---|---|---|---|---|---|
# | 1 | e + CO2 → CO2⁺ + 2 e | 5.4e-11 | 10 | O⁻ + O3 → O2 + O2 + e | 3.0e-10 |
# | 2 | e + CO2 → CO + O + e | 5.8e-11 | 11 | e + CO2⁺ → CO + O | 6.5e-7 |
# | 3 | e + CO2 → CO + O⁻ | 7.0e-12 | 12 | O2⁻ + CO2⁺ → CO + O2 + O | 6.0e-7 |
# | 4 | e + O3 → O + O2 + e | 2.0e-9 | 13 | O + O + M → O2 + M | 5.2e-35 exp(900/T) |
# | 5 | e + O2 → O + O + e | 2.0e-9 | 14 | O + O2 + M → O3 + M | 4.5e-34 (T/298)^-2.70 |
# | 6 | e + O2 → O + O⁻ | 4.0e-11 | 15 | O + O3 → O2 + O2 | 8.0e-12 exp(-17.13/T) |
# | 7 | e + O2 + M → O2⁻ + M | 3.0e-30 | 16 | O + CO + M → CO2 + M | 1.7e-33 exp(-1510/T) |
# | 8 | O⁻ + CO → CO2 + e | 5.5e-10 | 17 | O3 + M → O2 + O + M | 4.1e-10 exp(-11430/T) |
# | 9 | O⁻ + O2 → O3 + e | 1.0e-12 | | | |
#
# The authors compute the electron constants (1 to 7) for pure CO2. A pulse of 60 ns comes every 0.029 s (PDF p. 16).
#
# **As run here.** A pulse is an instantaneous dose. Its strength is the *fluence* $\Phi$, the integral of the electron density over the pulse (s/cm3). It splits $(k_1+k_2+k_3)\,\Phi\, n_{CO_2}$ of the CO2, and of
# O3 and O2 the fractions $1-e^{-k_4\Phi}$ and $1-e^{-k_5\Phi}$. The ion CO2⁺ turns at once into CO + O (R11). The O⁻ made by R3 and R6 is shared over CO, O2 and O3 in
# proportion to their rates (R8, R9, R10). Between two pulses reactions 13 to 17 run at constant volume; with $M$ the sum of all densities,
#
# $$\frac{d n_{CO}}{dt} = -k_{16} n_O n_{CO} M,\quad
# \frac{d n_{O_2}}{dt} = k_{13} n_O^2 M - k_{14} n_O n_{O_2} M + 2 k_{15} n_O n_{O_3} + k_{17} n_{O_3} M,\ \ldots$$
#
# The conversion is $X = n_{CO}/(n_{CO}+n_{CO_2})$. In `model.py`, `Chemistry` holds the constants under the names `k1` to `k17`, and `Pulsed` runs the pulses.

# %% [markdown]
# ## Parameters and assumptions
#
# Chosen by this page, because the paper does not print it or because the print leaves a question:
#
# - **CHOSEN: 17.13 in reaction 15 is read as 17.13 kJ/mol**, so 2060 K. With 17.13 K the ozone comes out far too low (R1). Koelman et al. (2017) print the same prefactor with 2056 K.
# - **CHOSEN: 1 atm.** The pressure of the model is not printed.
# - **CHOSEN: 0.75 J/cm3 per pulse.** Figs. 11 and 12 are for 129 J/cm3 in the model and run to 5 s, which is 172 pulses.
# - **CHOSEN: the fluence.** Up to 5 s each pulse splits, at 400 K, as much CO2 as Fig. 11 draws at that time (sum of reactions 1 to 3); after that it stays constant. The same sequence is then used in all runs, unless a line says otherwise. The electron
#   density is thus an input here. The paper computes it, and gives its decrease through attachment to oxygen as the first of two causes for the flattening of the conversion; the second is the back reaction (PDF p. 9).
# - **Same fluence means same energy per molecule.** The paper defines the energy input as power over gas flow (Eq. E8, PDF p. 15), and the flow is set in amount of gas (mass flow controllers, p. 14). All energies on this page are per cm3 of the gas at 400 K and 1 atm.
# - Reactions 7 and 12 are left out: the plan check of this page, with a network that has all ions, found no effect in the fourth digit.
# - **The stop** is the conversion that one more pulse no longer changes. A second, simpler form uses a steady electron density of 1e8 cm-3 at constant pressure ("steady electrons").
#
# For the gap: the geometry of PDF p. 14 (tube 16.54 mm inside, rod 13 mm, electrode 90 mm); CHOSEN are walls at 300 K, all power as uniform heat, conduction only and plug flow. The highest energy efficiency in the paper is 8 % (PDF p. 10), so at most about that share leaves as chemical energy.
# The conductivity of CO2 is a power law through 0.00950 W/m/K at 200 K and 0.01665 at 300 K (Bird, Stewart and Lightfoot 2002, Table 9.1-2), extrapolated above 300 K; its heat capacity is 37.1 + 0.042 (T - 300) J/mol/K (CHOSEN).

# %%
C15 = M.Chemistry()                       # Table 1 of the 2015 paper
OTHER = load_data("rate-constants-other-papers.csv", page=PAGE).set_index(["set", "constant"])
N_A = 6.02214076e23
UNIT = {"cm6/s": 1.0, "cm3/s": 1.0, "m6/s": 1e12, "m3/s": 1e6, "cm6/mol2/s": 1 / N_A**2}


def printed(source, constant, for_co2=True):
    """A constant of another paper as (A, n, Tref, E) in cm and s, with its factor for CO2 as the third body when it prints one."""
    r = OTHER.loc[(source, constant)]
    factor = r["factor_CO2"] if for_co2 and np.isfinite(r["factor_CO2"]) else 1.0
    return (float(r["A"]) * UNIT[r["A_unit"]] * factor, float(r["n"]), float(r["Tref_K"]), 1510.0 if r["E_unit"] == "cal/mol" else float(r["E"]))


K12 = {k: printed("aerts2012", k) for k in ("k13", "k14", "k15", "k16")}
SETS = {
    "2015": C15,
    "k16 of 2012": replace(C15, k16=K12["k16"]),
    "k16 of Koelman": replace(C15, k16=printed("koelman2017", "k16")),
    "k16 for CO2": replace(C15, k16=printed("gri30", "k16")),
    "k14 of 2012": replace(C15, k14=K12["k14"]),
    "k14 of Koelman": replace(C15, k14=printed("koelman2017", "k14")),
    "k13 of 2012": replace(C15, k13=K12["k13"]),
    "k13 to k16 of 2012": replace(C15, **K12),
    "k16 fixed at its 400 K value": C15.frozen("k16", 400.0),
    "k16 fixed at its 300 K value": C15.frozen("k16", 300.0),
    "R15 with 17.13 K": replace(C15, k15=(8.0e-12, 0.0, 1.0, 17.13)),
    "k14 x 0.07, k16 x 1.13": C15.scaled("k14", 0.07).scaled("k16", 1.13),
}
print("k16 before exp(-1510/T), cm6/s, for CO2 as the third body where the source prints a factor:")
for s_ in ("aerts2012", "koelman2017", "vermeiren2020", "gri30", "kotov2023"):
    print(f"  {s_:14} {printed(s_, 'k16')[0]:.2e}   {OTHER.loc[(s_, 'k16'), 'place']}")
print(f"  {'aerts2015':14} {C15.k16[0]:.2e}   Table 1, PDF p. 9")
print(f"k15 at 400 K, cm3/s: Table 1 read as kJ/mol {C15.k('k15', 400.0):.2e}, 2012 paper {SETS['k13 to k16 of 2012'].k('k15', 400.0):.2e}, "
      f"Koelman et al. {replace(C15, k15=printed('koelman2017', 'k15')).k('k15', 400.0):.2e}, Table 1 with 17.13 K {SETS['R15 with 17.13 K'].k('k15', 400.0):.2e}")

# %% [markdown]
# Two notes on this list. Reaction 66 of the 2012 paper is printed as "O + CO2 + M → CO2 + M"; Koelman et al. (2017) print O + CO + M → CO2 + M with the same number and exponent, and it is read so here. Aerts et al. (2012), Aerts et al. (2015), Koelman
# et al. (2017) and Vermeiren and Bogaerts (2020) share A. Bogaerts as an author, and are called papers of the same group; GRI-Mech 3.0 and Kotov et al. (2023) come from others. The value written "k16 for CO2" is that of
# GRI-Mech 3.0 with its factor 3.5 for CO2; the 2020 paper and Kotov et al. print the same to within a rounding.

# %% [markdown]
# ## The data
#
# Four files with points read from the figures of the paper (tier 4: curves of a model, not measurements), the constants of the other papers, and the check values. The measured conversions (Figs. 2, 3 and 8) are not used: the
# paper brings its model to them with the factor 7 on the energy, which it calls "a kind of fitting parameter" (PDF p. 7). Fig. 9 also has a curve of the full model; the page does not explain why the two curves separate.

# %%
fig9 = load_data("aerts-2015-fig9.csv", page=PAGE)
f11 = load_data("aerts-2015-fig11.csv", page=PAGE)
f12 = load_data("aerts-2015-fig12a.csv", page=PAGE)
dens = load_data("aerts-2015-co2-density.csv", page=PAGE, dtype={"figure": str}).set_index("figure")["CO2_cm3"]
for name_ in ("aerts-2015-fig9.csv", "rate-constants-other-papers.csv"):
    print(cite_data(load_meta(name_, page=PAGE)))
DOSE = f11[["t_s", "R1_1e16", "R2_1e16", "R3_1e16"]].to_numpy(float) * [1, 1e16, 1e16, 1e16]
S11 = [(t, r * 1e16) for t, r in f11[["t_s", "R16_1e16"]].to_numpy(float) if t in (0.03, 0.5, 2.0, 5.0)]
S12 = [tuple(r) for r in f12.to_numpy(float) if r[0] in (0.5, 2.0, 5.0)]
DRAWN = fig9.set_index("sei_model_J_cm3")["conversion_reduced_pct"]

# %% [markdown]
# ## PyMRM implementation
#
# **The chemistry needs no pymrm.** It is a set of ordinary differential equations for one well-mixed gas, solved with SciPy (LSODA, relative tolerance 1e-9).
#
# **The gap is the pymrm model.** One unknown, $u = T/T_w$, on $n$ equal cells between rod and tube:
#
# $$\frac{\partial H(T)}{\partial t} = \frac1r\frac{\partial}{\partial r}\!\left(r\,\lambda(T)\frac{\partial T}{\partial r}\right) + q, \qquad H(T) = \int_{300}^{T}\frac{p\,c_p}{R\,T'}\,dT',$$
#
# with $T = T_w$ at both walls. $H$ is the heat stored per volume at constant pressure, $q$ the power per volume (zero behind the electrode) and $t$ the time since the gas entered. `construct_grad` and
# `construct_div` (`nu=1`, a cylinder) give the operators, once. The conductivity is taken at the face temperature. `NumJac((n, 1), axes_diagonals=[0])` supplies the Jacobian: here the function handed to it is the whole balance, which couples a cell to its neighbours. `newton` solves each backward Euler step.

# %%
CASES = {P: M.GapCase(power=P) for P in (40.0, 77.0, 133.0)}
gap40 = M.Gap(CASES[40.0], 40)
hot40 = gap40.steady()


def f_jac(u):
    """Residual and Jacobian of one time step, for the check."""
    f, J = gap40.numjac(lambda v: gap40.balance(v, CASES[40.0].q, np.ones((40, 1)), 1e-3), u.reshape(40, 1))
    return f.reshape(-1, 1), J


jac_check = checks.check_jacobian(f_jac, hot40.reshape(-1, 1))
print("Jacobian of a time step against differences:", jac_check)

# %% [markdown]
# ## Results
#
# ### The runs

# %%
CACHE = {}


def run(name, T, dose="molecule", n=1320, **kw):
    """A pulsed run, solved once. ``dose``: 'molecule' (the common fluence), 'volume' (that times n(400)/n(300)), 'drawn' (the rates of Fig. 11)."""
    key = (name, T, dose, n, tuple(sorted(kw.items())))
    if key not in CACHE:
        solver = M.Pulsed(SETS[name], T, DOSE, **kw)
        phi = None
        if dose != "drawn":
            phi = run("2015", 400.0, "drawn").fluence * (1.0 if dose == "molecule" else M.density(400.0) / M.density(T))
        CACHE[key] = solver.run(n, phi)
    return CACHE[key]


BASE4, BASE3 = run("2015", 400.0, "drawn"), run("2015", 300.0)
PHI = BASE4.fluence


def pulsed_stop(name, T):
    """Conversion at which the train of equal pulses stops."""
    return M.Pulsed(SETS[name], T, DOSE).stop(PHI[-1], (BASE4 if T > 350 else BASE3).y[-1])


ENERGIES = (25, 50, 129, 300, 500, 990)
VOL3 = run("2015", 300.0, "volume")
RUNS = {"k16 of 2012": run("k16 of 2012", 400.0), "k16 for CO2": run("k16 for CO2", 400.0), "frozen": run("k16 fixed at its 400 K value", 300.0)}
GAPT = {P: M.exact_mean_max(c) for P, c in CASES.items()}
TT = {P: M.thermal_times(CASES[P]) for P in (40.0, 133.0)}

# %% [markdown]
# **Check values.** Before any claim, the functions are compared with a table made by another script. The rows of the pulsed runs use the same pulse scheme, so they guard the typing only. The other rows come from
# other routes: a network of all 17 reactions with ions and a resolved pulse (`net_*`, 4 %), time integration of the steady state, quadrature, and the method of lines for the gap.

# %%
got = {"T_density_12A": M.temperature_of(dens["12A"]), "T_density_12B": M.temperature_of(dens["12B"]), "E15_K_if_kJ": C15.k15[3]}
for T in (300.0, 400.0):
    t_ = f"{T:.0f}"
    got[f"M_{t_}"] = M.density(T)
    for k in ("k13", "k14", "k15", "k16", "k17"):
        got[f"{k}_{t_}"] = C15.k(k, T)
        if k != "k17":
            got[f"{k}_2012_{t_}"] = SETS["k13 to k16 of 2012"].k(k, T)
    got[f"k16_CO2_{t_}"] = SETS["k16 for CO2"].k("k16", T)
    for a_, b_ in (("k14_2012", "k14 of 2012"), ("k16_2012", "k16 of 2012"), ("k16_CO2", "k16 for CO2")):
        got[f"steady_{t_}_{a_}"] = M.steady_conversion(SETS[b_], T)
for T in (300.0, 350.0, 400.0, 450.0):
    got[f"rule_{T:.0f}"], got[f"steady_{T:.0f}"] = M.hand_rule(C15, T), M.steady_conversion(C15, T)
got["rule_300_noR6"] = M.hand_rule(C15, 300.0, r6=False)
got["rule_300_noR6_noeO3"] = M.hand_rule(C15, 300.0, r6=False, e_o3=False)
got["fluence_1"], got["fluence_172"] = PHI[0], PHI[171]
for lab, r_ in (("400", BASE4), ("300", BASE3), ("300vol", VOL3)):
    for s_ in ENERGIES:
        got[f"X_{lab}_{s_}"] = r_.at(s_)
    for s_ in (129, 990):
        got[f"net_X_{lab}_{s_}"] = r_.at(s_)
for lab, r_ in (("p400", BASE4), ("p300", BASE3)):
    for j_, sp in ((1, "CO"), (3, "O2"), (4, "O3")):
        got[f"{lab}_{sp}_172"] = r_.y[171, j_]
    got[f"{lab}_R16_172"] = r_.r16[171]
    got[f"{lab}_rmsfactor"] = M.rms_factor(r_, S11, S12)[0]
got["X_400_k16_2012_990"] = RUNS["k16 of 2012"].at(990)
got["X_400_k16_CO2_129"], got["X_400_k16_CO2_990"] = RUNS["k16 for CO2"].at(129), RUNS["k16 for CO2"].at(990)
got["X_300_k16frozen_129"], got["X_300_k16frozen_990"] = RUNS["frozen"].at(129), RUNS["frozen"].at(990)
for P, (mean_, max_) in GAPT.items():
    got[f"gap_{P:.0f}W_Tmean"], got[f"gap_{P:.0f}W_Tmax"] = mean_, max_
for P, d_ in TT.items():
    got[f"heat_{P:.0f}W_t90"], got[f"heat_{P:.0f}W_tcool1K"] = d_["t90"], d_["tcool"]
assert_check_values(got, page=PAGE)
print(f"{len(got)} rows agree within their tolerance")

# %% [markdown]
# ### R1. Which temperature do the figures of the paper fit?

# %%
def scores():
    """rms factor on the 13 drawn numbers for each reading of the temperature."""
    f = lambda r: M.rms_factor(r, S11, S12)[0]   # noqa: E731
    return {
        "400 K": f(BASE4), "300 K": f(BASE3), "300 K, dose as drawn": f(run("2015", 300.0, "drawn", 172)),
        "400 K, R15 with 17.13 K": f(run("R15 with 17.13 K", 400.0, n=172)),
        "300 K, dose as drawn, k14 x 0.07, k16 x 1.13": f(run("k14 x 0.07, k16 x 1.13", 300.0, "drawn", 172)),
        "400 K, k16 for CO2": f(RUNS["k16 for CO2"]),
    }


SCORE = scores()
N_SCORE = M.rms_factor(BASE4, S11, S12)[1]
T12 = {p: M.temperature_of(n) for p, n in dens.items()}
print(f"CO2 density at the start: Fig. 12A {dens['12A']:.2e} cm-3 = {T12['12A']:.0f} K at 1 atm; Fig. 12B {dens['12B']:.2e} = {T12['12B']:.0f} K; 300 K would be {M.density(300.0):.2e}")
print(f"\n{'reading':<50} rms factor on {N_SCORE} drawn numbers")
for k_, v_ in SCORE.items():
    print(f"{k_:<50} {v_:8.2f}")
ALL11, ALL12A = [(t, r * 1e16) for t, r in f11[["t_s", "R16_1e16"]].to_numpy(float)], [tuple(r) for r in f12.to_numpy(float)]
WIDE = {k_: M.rms_factor(r_, ALL11, ALL12A) for k_, r_ in (("400 K", BASE4), ("300 K", BASE3))}
print(f"the same on every point read, {WIDE['400 K'][1]} numbers: 400 K {WIDE['400 K'][0]:.2f}, 300 K {WIDE['300 K'][0]:.2f}")
OFF = max((run_ / d_, t_) for t_, d_ in ALL11 for run_ in [BASE4.r16[round(t_ / M.T_PULSE) - 1]])
print(f"largest excess of the 400 K run over a drawn rate of O + CO + M: {OFF[0]:.1f} times, at {OFF[1]} s; at 5 s {BASE4.r16[171] / S11[-1][1]:.2f} times")
O3_RATIO = S12[-1][3] / run("R15 with 17.13 K", 400.0, n=172).y[171, 4]
X12, X9 = S12[-1][1] / dens["12A"], DRAWN[129]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
t_ = np.arange(1, 173) * M.T_PULSE
for r_, c_, l_ in ((BASE4, RED, "400 K"), (BASE3, BLUE, "300 K")):
    for j_, st in ((1, "-"), (3, "--"), (4, ":")):
        ax[0].semilogy(t_, r_.y[:172, j_], st, color=c_, label=f"{M.SPECIES[j_]}, {l_}")
    ax[1].plot(t_, r_.r16[:172] / 1e16, color=c_, label=f"page, {l_}")
for sp, mk in (("CO", "o"), ("O2", "s"), ("O3", "^")):
    ax[0].semilogy(f12["t_s"], f12[f"{sp}_cm3"], mk, color="k", ms=4, mfc="none", label=f"{sp}, drawn (Fig. 12A)")
ax[1].plot(f11["t_s"], f11["R16_1e16"], "ko", ms=4, mfc="none", label="drawn (Fig. 11)")
ax[0].set(xlabel="time (s)", ylabel="density (cm$^{-3}$)", ylim=(3e14, 1e19), title="CO, O$_2$, O$_3$ at 129 J/cm$^3$ (model)")
ax[1].set(xlabel="time (s)", ylabel="rate of O + CO + M ($10^{16}$ cm$^{-3}$ s$^{-1}$)", title="CO burnt by O atoms", ylim=(0, None))
ax[0].legend(fontsize=6.5, ncol=2)
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("""With the printed constants and 1 atm, 400 K returns the curves of Figs. 11 and 12 within an rms factor of <<a:.2f>> (1 is exact) and 300 K within <<b:.1f>>. On all <<nw:d>> points read from these figures the factors are <<aw:.2f>> and <<bw:.1f>>. The CO2 density drawn in Fig. 12 is that of <<t1:.0f>> to <<t2:.0f>> K at 1 atm;
one pixel of Fig. 12A is 34 K. So the drawn runs look like runs at about 400 K, the temperature of the 2012 description. This does not fix the temperature: with the constant of O + O2 + M multiplied by 0.07 and that of O + CO + M by 1.13, 300 K scores <<c:.2f>>
(factors CHOSEN from a fit made while this page was planned; the two other papers read here that print a constant of O + O2 + M give a larger one, not a smaller one). With reaction 15 at 17.13 K instead of 17.13 kJ/mol the drawn ozone at 5 s is <<o:.0f>> times the computed one.

Not explained: at 129 J/cm3 Fig. 12 has <<x12:.1f>> % conversion and Fig. 9 <<x9:.1f>> %. The page's run at 400 K gives <<x:.1f>> %.""",
    nw=WIDE["400 K"][1], aw=WIDE["400 K"][0], bw=WIDE["300 K"][0], a=SCORE["400 K"], b=SCORE["300 K"], c=SCORE["300 K, dose as drawn, k14 x 0.07, k16 x 1.13"], t1=min(T12.values()), t2=max(T12.values()), o=O3_RATIO, x12=100 * X12, x9=X9, x=100 * BASE4.at(129))

# %% [markdown]
# ### R2. Conversion against energy at 300 and 400 K

# %%
S = np.arange(1, 1321) * M.E_PULSE


def headline(cold, warm):
    """The numbers of the comparison of two runs: conversions, ratios, and energies found as roots of an interpolant through the pulses."""
    x3, x4 = PchipInterpolator(S, cold.conversion), PchipInterpolator(S, warm.conversion)

    def energy(f, level):
        found = checks.find_roots(lambda e: float(f(e)) - level, S[0], S[-1], n_scan=400)["roots"]
        return found[0] if len(found) == 1 else np.nan

    e15, e10, e8 = energy(x4, 0.15), energy(x4, 0.10), energy(x4, 0.08)
    d = {"x300_129": 100 * cold.at(129), "x400_129": 100 * warm.at(129), "x300_990": 100 * cold.at(990), "x400_990": 100 * warm.at(990),
         "e15": e15, "ratio_15": float(x3(e15)) / 0.15, "ratio_10": float(x3(e10)) / 0.10, "ratio_8": float(x3(e8)) / 0.08,
         "energy_factor": energy(x4, cold.at(129)) / 129}
    d.update(ratio_129=d["x300_129"] / d["x400_129"], ratio_990=d["x300_990"] / d["x400_990"])
    return d


H = headline(BASE3, BASE4)
STOP = {(n, T): (100 * pulsed_stop(n, T), 100 * M.steady_conversion(SETS[n], T)) for T in (300.0, 400.0)
        for n in ("2015", "k16 of 2012", "k16 of Koelman", "k16 for CO2", "k14 of 2012", "k14 of Koelman", "k13 of 2012", "k13 to k16 of 2012")}
fig, ax = plt.subplots(figsize=(8.4, 4.9))
ax.plot(S, 100 * BASE3.conversion, color=BLUE, lw=2.4, label="300 K")
ax.plot(S, 100 * BASE4.conversion, color=RED, lw=2.4, label="400 K")
ax.plot(S, 100 * VOL3.conversion, color=BLUE, lw=0.9, ls="-.", label="300 K, same energy per volume")
ax.plot(fig9["sei_model_J_cm3"], fig9["conversion_reduced_pct"], "ko", ms=4.5, mfc="none", label="drawn by Aerts et al. (Fig. 9, simplified model)")
for T_, c_ in ((300.0, BLUE), (400.0, RED)):
    v_ = STOP["2015", T_][0]
    ax.axhline(v_, color=c_, ls="--", lw=1.2)
    ax.text(12, v_ + 0.8, f"stop at {T_:.0f} K: {v_:.0f} %", color=c_, fontsize=9)
ax.axhline(15, color=GREY, lw=1.2, ls=":")
ax.text(995, 12.6, "paper: use the set up to 15 %", color=GREY, fontsize=8.5, ha="right")
ax.set(xlim=(0, 1000), ylim=(0, 60), xlabel="energy input in the model (J/cm$^3$)", ylabel="CO$_2$ conversion (%)", title="Same 17 reactions, same energy per molecule: 100 K changes the answer")
top = ax.secondary_xaxis("top", functions=(lambda x: x / 7, lambda x: x * 7))
top.set_xlabel("energy input on the axis of the measurements = model / 7 (J/cm$^3$)")
ax.legend(loc="lower right", fontsize=8.5, ncol=2)
fig.tight_layout()
plt.show()
print("energy, J/cm3 (model)    " + "".join(f"{s:8d}" for s in ENERGIES))
print("energy, J/cm3 (model/7)  " + "".join(f"{s / 7:8.1f}" for s in ENERGIES))
for l_, r_ in (("X at 300 K (%)", BASE3), ("X at 400 K (%)", BASE4), ("X at 300 K, per volume (%)", VOL3)):
    print(f"{l_:<25}" + "".join(f"{100 * r_.at(s):8.1f}" for s in ENERGIES))
print(f"{'ratio 300 K / 400 K':<25}" + "".join(f"{BASE3.at(s) / BASE4.at(s):8.2f}" for s in ENERGIES))
print(f"{'ratio, per volume':<25}" + "".join(f"{VOL3.at(s) / BASE4.at(s):8.2f}" for s in ENERGIES))
print(f"X at 400 K minus drawn, points: {H['x400_990'] - DRAWN[990]:+.1f} at 990 J/cm3 (page {H['x400_990']:.1f}, drawn {DRAWN[990]:.1f})")
SHARES = run("2015", 400.0, "drawn", shares="figure")
FAR = {k_: max(abs(100 * r_.at(e) - x) for e, x in DRAWN.items()) for k_, r_ in (("400 K", BASE4), ("300 K", BASE3))}

# %%
say("""The two curves separate from the start: 300 K gives <<r25:.2f>> times the conversion of 400 K at 25 J/cm3 (model), <<r1:.2f>> times at 129 and <<r9:.2f>> times at 990. To reach at 400 K what 300 K gives at 129 J/cm3 takes <<f:.2f>> times the energy; what 300 K gives at 990 J/cm3 lies above the
stop at 400 K, so no energy reaches it. The 400 K run arrives at the 15 % limit of the paper at <<e:.0f>> J/cm3 (model; <<em:.0f>> on the measured axis), where 300 K has <<q15:.2f>> times as much; at 10 % the factor is <<q10:.2f>>.

**The comparison must be made at equal energy per molecule.** At equal energy per *volume* and equal number of pulses the gas at 300 K, <<n:.2f>> times denser, gets less energy per molecule, and the two curves cross between 50 and 129 J/cm3 (thin line; ratio <<v5:.2f>> at 50 and <<v:.2f>> at 129). The difference is then still a factor <<v9:.1f>> at 990.

**Against the paper.** At the right end of Fig. 9 the run at 400 K is <<d:.1f>> points below the drawn curve. With the ratios R1 : R2 : R3 of Fig. 11 instead of those of Table 1 (and the dose from R2 alone) it gives <<s:.1f>> %, drawn <<dr:.1f>> %. At low energy the agreement is
poor: at 25 J/cm3 the drawn curve has <<l0:.1f>> %, the page <<l4:.1f>> % at 400 K and <<l3:.1f>> % at 300 K. Over all <<np:d>> points read from Fig. 9 the largest distance is <<m4:.1f>> points for 400 K and <<m3:.1f>> for 300 K. The energy scale of the page rests on one pair of numbers, 129 J/cm3 at 5 s, and that is where Figs. 9 and 12 differ too.""",
    l0=DRAWN[25], l4=100 * BASE4.at(25), l3=100 * BASE3.at(25), np=len(DRAWN), m4=FAR["400 K"], m3=FAR["300 K"], r25=BASE3.at(25) / BASE4.at(25), r1=H["ratio_129"], r9=H["ratio_990"], f=H["energy_factor"], e=H["e15"], em=H["e15"] / 7, q15=H["ratio_15"], q10=H["ratio_10"], n=4 / 3,
    v5=VOL3.at(50) / BASE4.at(50), v=VOL3.at(129) / BASE4.at(129), v9=VOL3.at(990) / BASE4.at(990), d=DRAWN[990] - H["x400_990"], s=100 * SHARES.at(990), dr=DRAWN[990])

# %% [markdown]
# ### R3. Why the conversion stops, and a hand rule
#
# Electrons split O2 as well as CO2, and each O2 split gives two O atoms. An O atom has two ways out. It can meet O2 and make ozone (R14), and the ozone then takes up a second O atom and becomes O2 again (R15). Or it can meet CO and burn it
# back to CO2 (R16). The more CO and O2 there is, the more O atoms are made and the more of them meet CO. The conversion stops when the CO burnt equals the CO made. The ratio $k_{16}/k_{14}$ says how the atoms divide, and it rises with
# temperature.
#
# The balances of O2, O3, CO and of all O atoms, with only R1 to R6, R8, R11 and R14 to R16 and with all O⁻ going to CO, give by hand
#
# $$\frac{X}{1-X} = \frac{k_1+k_2}{(k_5+k_6)\,o\,\dfrac{k_{16}}{k_{14}} + \dfrac{k_6}{2+3\rho}},\quad a=\frac{k_{14}M}{k_{15}},\quad \kappa=\frac{k_4}{k_5+k_6},\quad o=\frac{1+\sqrt{1+4\kappa a}}2,\quad \rho=\frac{n_{O_3}}{n_{O_2}}=\frac ao .$$
#
# Here $o$ is the number of O2 and O3 molecules split by electrons per O2 split, and the last term is R6 followed by R8: each O⁻ from O2 burns one CO. The rule was derived for this page; it was not found in the papers read. It needs R13 and R17 to be small.

# %%
TS = (300.0, 350.0, 400.0, 450.0)
RULE = {T: (100 * M.hand_rule(C15, T), 100 * M.steady_conversion(C15, T)) for T in TS}
print("T (K)   hand rule   steady electrons   train of pulses   steady electrons at 1e7 and 1e9 cm-3   (stop, %)")
for T in TS:
    p_ = 100 * pulsed_stop("2015", T)
    print(f"{T:.0f} {RULE[T][0]:12.1f} {RULE[T][1]:14.1f} {p_:18.1f} {100 * M.steady_conversion(C15, T, ne=1e7):22.1f} {100 * M.steady_conversion(C15, T, ne=1e9):8.1f}")


def power_law(name, T):
    """d ln(stop) / d ln(k) from a change of 10 % up and down, all else equal."""
    up, down = (M.steady_conversion(C15.scaled(name, f), T) for f in (1.1, 1 / 1.1))
    return np.log(up / down) / np.log(1.21)


print("\nchange of the stop for 1 % more of each constant, in % of itself (steady electrons):")
KS = ("k1", "k2", "k3", "k4", "k5", "k6", "k8", "k9", "k10", "k13", "k14", "k15", "k16", "k17")
print("T (K) " + "".join(f"{k:>7}" for k in KS))
for T in (300.0, 400.0):
    print(f"{T:.0f}   " + "".join(f"{power_law(k, T):7.2f}" for k in KS))

# %% [markdown]
# The hand rule stays within one point of the full set. The table of sensitivities shows which constants count: those of CO2 and O2 splitting by electrons (k1, k2, k5), and k14 and k16. The electron constants are held the same at both
# temperatures here; k14 and k16 carry the temperature.

# %% [markdown]
# ### R4. The source of k16, and of k14

# %%
ALL12 = {T: run("k13 to k16 of 2012", T) for T in (300.0, 400.0)}
K13 = run("k13 of 2012", 400.0)
LABEL = {"2015": "Table 1 (2015): 1.7e-33", "k16 of 2012": "k16 of Aerts 2012: 8.2e-34", "k16 of Koelman": "k16 of Koelman 2017: 2 x 8.2e-34", "k16 for CO2": "k16 for CO2, 2020 paper, GRI, Kotov: 5.8e-33",
         "k14 of 2012": "k14 of Aerts 2012", "k14 of Koelman": "k14 of Koelman 2017", "k13 of 2012": "k13 of Aerts 2012", "k13 to k16 of 2012": "k13 to k16 of Aerts 2012"}
print(f"{'stop (%)':<48}{'pulses':>14}{'steady electrons':>22}\n{'constants':<48}{'300 K':>7}{'400 K':>7}{'300 K':>13}{'400 K':>9}")
for n_, l_ in LABEL.items():
    a_, b_ = STOP[n_, 300.0], STOP[n_, 400.0]
    print(f"{l_:<48}{a_[0]:7.1f}{b_[0]:7.1f}{a_[1]:13.1f}{b_[1]:9.1f}")
Tg = np.linspace(300, 450, 31)
fig, ax = plt.subplots(figsize=(7.4, 4.0))
for n_, c_, l_ in (("k16 of 2012", "#2a9d8f", "k16 of Aerts et al. 2012"), ("2015", "k", "Table 1 (2015)"), ("k16 for CO2", "#d1780b", "k16 for CO2: Vermeiren 2020, GRI-Mech, Kotov 2023")):
    ax.plot(Tg, [100 * M.steady_conversion(SETS[n_], T) for T in Tg], color=c_, lw=2, label=l_)
ax.plot(Tg[::5], [100 * M.hand_rule(C15, T) for T in Tg[::5]], "ko", mfc="none", ms=5, label="hand rule, Table 1")
ax.set(xlabel="gas temperature (K)", ylabel="conversion at the stop (%)", ylim=(0, 75), title="The stop depends on the temperature and on whose k16 is used")
ax.legend(fontsize=8.5)
fig.tight_layout()
plt.show()
ALL = {f"x{T:.0f}_{s}": 100 * ALL12[T].at(s) for T in (300.0, 400.0) for s in (129, 990)}
print("all four constants of 2012, X at 300 and 400 K (%): " + "; ".join(f"{s} J/cm3: {ALL[f'x300_{s}']:.1f} and {ALL[f'x400_{s}']:.1f}" for s in (129, 990)))

# %%
say("""At 400 K the train of pulses stops at <<a:.0f>>, <<b:.0f>> or <<c:.0f>> % with the constant of O + CO + M of 2012, of 2015 and of 2020 (for CO2 as the third body). Koelman et al. (2017) print the number of 2012 with a factor 2 for CO2, which is within a few percent of the value of 2015.
The page shows a spread; it does not say which value is right. The constant for CO2 is used here for the whole gas, although the sources give CO and O2 other factors.

The source of k14 matters as much: the value of 2012 is <<k:.1f>> times that of 2015 at 400 K and lifts the stop to <<d:.0f>> %. **With all four constants of 2012 the temperature hardly matters at 129 J/cm3** (<<e3:.1f>> % at 300 K, <<e4:.1f>> % at 400 K); at 990 J/cm3 it is
<<f3:.0f>> and <<f4:.0f>> %. The finding at the top is therefore one about the set printed in 2015. The constant of O + O + M (k13) does next to nothing to the stop with steady electrons, but in the pulses, where the O atoms come in bursts, the value of 2012 gives <<g:.1f>> instead of <<h:.1f>> % at 990 J/cm3 and 400 K.""",
    a=STOP["k16 of 2012", 400.0][0], b=STOP["2015", 400.0][0], c=STOP["k16 for CO2", 400.0][0], k=SETS["k14 of 2012"].k("k14", 400.0) / C15.k("k14", 400.0), d=STOP["k14 of 2012", 400.0][0],
    e3=ALL["x300_129"], e4=ALL["x400_129"], f3=ALL["x300_990"], f4=ALL["x400_990"], g=100 * K13.at(990), h=H["x400_990"])

# %% [markdown]
# ### R5. Which temperature then? The gap between the electrodes

# %%
FLOWS = (10.0, 50.0, 500.0)
STOP_GAP = {P: 100 * M.steady_conversion(C15, GAPT[P][0]) for P in CASES}
WIDER = M.GapCase(power=40.0, r_in=5.0e-3)          # the rod of 10 mm, also used in the paper
T_WIDER = M.thermal_times(WIDER, dts=(4e-3, 2e-3, 1e-3), t_heat=0.8, t_cool=1.2)
LEN = {(P, F): 100 * CASES[P].velocity(F) * TT[P]["tcool"] for P in TT for F in FLOWS}
print("power (W)   mean T (K)   highest T (K)   pymrm mean, 40 cells   stop at the mean T, steady electrons (%)")
for P, c_ in CASES.items():
    g_ = M.Gap(c_, 40)
    print(f"{P:8.0f} {GAPT[P][0]:12.1f} {GAPT[P][1]:14.1f} {g_.mean(g_.steady()):18.1f} {STOP_GAP[P]:24.1f}")
print("\npower (W)   90 % of the rise after (s)   mean within 1 K of the wall behind the electrode after (s)   length for that at " + ", ".join(f"{F:.0f}" for F in FLOWS) + " ml/min (cm)")
for P, d_ in TT.items():
    print(f"{P:8.0f} {d_['t90']:20.3f} {d_['tcool']:40.3f} {'':16}" + "".join(f"{LEN[P, F]:8.2f}" for F in FLOWS))
L_WIDER = 100 * WIDER.velocity(1000.0) * T_WIDER["tcool"]
print(f"\nat 1000 ml/min, the highest flow of the paper: {2 * LEN[40.0, 500.0]:.1f} cm (40 W) and {2 * LEN[133.0, 500.0]:.1f} cm (133 W); with a rod of 10 mm at 40 W (mean {T_WIDER['T_hot']:.0f} K, {T_WIDER['tcool']:.2f} s): {L_WIDER:.1f} cm")
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
r_ = np.linspace(CASES[40.0].r_in, CASES[40.0].r_out, 200)
for (P, c_), col in zip(CASES.items(), ("#e9a23b", "#d1603d", "#8c1c13")):
    g_ = M.Gap(c_, 40)
    ax[0].plot(r_ * 1e3, M.exact_profile(c_, r_), color=col, label=f"{P:.0f} W")
    ax[0].plot(g_.r_c[::3] * 1e3, 300 * g_.steady()[::3, 0], "o", color=col, ms=3.5)
    if P in TT:
        ax[1].plot(100 * c_.velocity(500.0) * TT[P]["t_cool"], TT[P]["T_cool"], color=col, label=f"{P:.0f} W")
ax[0].set(xlabel="radius (mm)", ylabel="gas temperature (K)", title="Under the electrode (lines exact, dots pymrm)")
ax[1].set(xlabel="distance behind the electrode (cm)", ylabel="mean gas temperature (K)", title="Behind the electrode, 500 ml/min")
ax[1].axhline(301, color=GREY, ls=":", lw=1)
ax[0].legend()
ax[1].legend()
fig.tight_layout()
plt.show()

# %%
say("""With conduction alone and walls at 300 K, 40 W already puts the mean gas temperature at <<a:.0f>> K and 133 W at <<b:.0f>> K; the conversion at the stop goes from <<sa:.0f>> to <<sb:.0f>> % between them. Behind the electrode the gas loses this heat to the walls in <<ta:.2f>> to <<tb:.2f>> s, within <<l:.1f>> cm at 500 ml/min and less
at lower flows. The paper reads the gas temperature at the inlet and the outlet of the reactor, a tube of 200 mm with an electrode of 90 mm (PDF p. 14); it does not print the distance from the electrode to the detector. **In this model, a detector more than <<l:.1f>> cm behind the electrode cannot tell how warm the gas was between the electrodes** at flows up to 500 ml/min with the rod of 13 mm. The length grows in proportion to the flow, and with a rod of 10 mm it is <<w:.1f>> cm at 1000 ml/min.
This says nothing about how warm the gas was in the experiment: the walls may have been warmer, and part of the heat is released in thin channels.""",
    w=L_WIDER, a=GAPT[40.0][0], b=GAPT[133.0][0], sa=STOP_GAP[40.0], sb=STOP_GAP[133.0], ta=TT[40.0]["tcool"], tb=TT[133.0]["tcool"], l=np.ceil(10 * max(LEN.values())) / 10)

# %% [markdown]
# ## Validation
#
# The verdict limits below were set before this page was run, but with the values of the planning runs known.

# %%
def exact_errors(case, ns=(20, 40, 80)):
    """Largest relative error of the profile and relative error of the mean against the closed form, per grid."""
    reference = replace(case, source_factor=1.0, nu=1)
    worst, mean = [], []
    for n in ns:
        g = M.Gap(case, n)
        u = g.steady()
        worst.append(np.abs(300 * u[:, 0] / M.exact_profile(reference, g.r_c) - 1).max())
        mean.append(abs(g.mean(u) / M.exact_mean_max(reference)[0] - 1))
    return worst, mean


def space_orders(**defect):
    """Errors on 40 cells and the orders on 20, 40, 80 cells, for 40 and 133 W."""
    d, orders = {}, []
    for P in (40.0, 133.0):
        worst, mean = exact_errors(replace(CASES[P], **defect))
        d[f"level_{P:.0f}"] = worst[1]
        for tag, e in (("max", worst), ("mean", mean)):
            o = [float(np.log2(e[0] / e[1])), float(np.log2(e[1] / e[2]))]
            d[f"order_{tag}_{P:.0f}"] = o[1]
            orders += o
    d["in_window"] = sum(1.8 <= o <= 2.2 for o in orders)
    d["margin"] = min(min(abs(o - 1.8), abs(o - 2.2)) for o in orders)
    d["orders"] = orders
    return d


SPACE = space_orders()
print("orders against the closed form, 20-40 and 40-80 cells:")
for i_, l_ in enumerate(("40 W, largest error of the profile", "40 W, mean temperature", "133 W, largest error of the profile", "133 W, mean temperature")):
    print(f"  {l_:<38} {SPACE['orders'][2 * i_]:.2f} {SPACE['orders'][2 * i_ + 1]:.2f}")
SELF = checks.observed_orders(lambda n: M.Gap(CASES[40.0], n).mean(M.Gap(CASES[40.0], n).steady()), (20, 40, 80))
print("mean temperature at 40 W, three grids against each other (no reference):", SELF)
print(f"largest relative error on 40 cells: {SPACE['level_40']:.1e} (40 W), {SPACE['level_133']:.1e} (133 W); limit 1e-3")
print(f"orders inside the planned window 1.8 to 2.2: {SPACE['in_window']} of {len(SPACE['orders'])}")


def second_route(factor=1.0):
    """LSODA against Radau over the first 35 pulses at 400 K; ``factor`` on k16 in the Radau run only."""
    other = M.Pulsed(C15.scaled("k16", factor), 400.0, DOSE, method="Radau", rtol=1e-7).run(35, PHI)
    return float(np.abs(other.conversion / BASE4.conversion[:35] - 1).max())


RADAU = second_route()
RULE_GAP = max(abs(a - b) for a, b in RULE.values())
print(f"LSODA against Radau: largest relative difference in the conversion below 1e-6 (here {RADAU:.1e})")
print(f"O atoms against C atoms over 1320 pulses: gap below 1e-9 (here {max(BASE3.atom_gap, BASE4.atom_gap):.1e}); an identity of the scheme")
print(f"heat put in minus heat to the walls minus heat stored: below 1e-6 of the heat (here {max(d['closure'] for d in TT.values()):.1e}); an identity of the scheme")
print(f"orders in time of the two gap times: {TT[40.0]['order_t90']:.3f}, {TT[40.0]['order_tcool']:.3f} (backward Euler: 1)")
print(f"hand rule minus steady electrons, largest of four temperatures: {RULE_GAP:.2f} points (limit 1)")

# %%
say("""**One planned window is missed.** The errors of the gap model were expected to fall with order 1.8 to 2.2. Only <<k:d>> of <<n:d>> orders lies there; the others are higher, up to <<m:.2f>>. The scheme converges to the closed form faster than expected on these grids; the cause was not looked for. The level is met with room: <<l:.0e>> against 1e-3 on 40 cells at 133 W.

The other checks hold. The checks of atoms and heat are identities: they hold by construction and only show that nothing was typed wrongly. The independent tests are the closed form for $T(r)$, the network with ions among the check values, the integration of the steady state there, and the hand rule.""",
    k=SPACE["in_window"], n=len(SPACE["orders"]), m=max(SPACE["orders"]), l=SPACE["level_133"])

# %% [markdown]
# ### A rule to reuse, tried on new cases

# %%
def rule_gaps(names, temperatures=TS, pressures=(1.0,), **kw):
    """Largest distance (points) between the hand rule and the steady state over sets, temperatures and pressures."""
    return max(100 * abs(M.hand_rule(c, T, p_atm=p, **kw) - M.steady_conversion(c, T, p_atm=p)) for c in names for T in temperatures for p in pressures)


PRINTED = [SETS[n] for n in LABEL]
TR = np.linspace(300.0, 450.0, 7)
GAP_PRINTED = rule_gaps(PRINTED, TR, (0.5, 0.75, 1.0))
FACT = (0.1, 1 / 3, 1.0, 3.0, 10.0)
GAP_WIDE = rule_gaps([C15.scaled("k14", a).scaled("k15", b).scaled("k16", c) for a in FACT for b in FACT for c in FACT], (300.0, 375.0, 450.0), (0.5, 1.0))
new = SETS["k16 for CO2"]
NEW = 100 * M.stop_conversion(350.0, new.k("k14", 350.0), new.k("k15", 350.0), new.k("k16", 350.0))
NEW_FULL = 100 * M.steady_conversion(new, 350.0)
print(f"new case, k16 for CO2 at 350 K: stop_conversion {NEW:.1f} %, full set {NEW_FULL:.1f} %")
for T, p in ((300.0, 0.5), (450.0, 1.0)):
    print(f"end of the range, {T:.0f} K and {p} atm, Table 1: {100 * M.stop_conversion(T, *(C15.k(k, T) for k in ('k14', 'k15', 'k16')), p_atm=p):.1f} %, full set {100 * M.steady_conversion(C15, T, p_atm=p):.1f} %")
print(f"largest gap over the {len(PRINTED)} sets of printed constants, 300 to 450 K, 0.5 to 1 atm: {GAP_PRINTED:.2f} points; with k14, k15, k16 of Table 1 each multiplied by 0.1 to 10: {GAP_WIDE:.2f} points")
for bad in (dict(T=500.0), dict(k16=-1e-35), dict(k16=3.9e-47), dict(p_atm=2.0)):
    try:
        M.stop_conversion(**{**dict(T=400.0, k14=2.0e-34, k15=4.6e-14, k16=3.9e-35), **bad})
        raise AssertionError("accepted")
    except ValueError as err:
        print("refused:", err)
with warnings.catch_warnings(record=True) as w_:
    warnings.simplefilter("always")
    M.stop_conversion(400.0, 2.0e-34, 4.6e-14, 1e-33)
    print("warned: ", w_[0].message)

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. Each row of the break table puts in one defect or one competing reading and shows which claims fail.

# %%
def collect(cold=BASE3, warm=BASE4, k16_2012=RUNS["k16 of 2012"], k16_co2=RUNS["k16 for CO2"], all12=ALL12, k13=K13, shares=SHARES):
    """Claims that rest on the pulsed runs."""
    h = headline(cold, warm)
    d = {f"c4_{k}": h[k] for k in ("x300_129", "x400_129", "x300_990", "x400_990", "ratio_129", "ratio_990", "ratio_15", "ratio_10", "energy_factor")}
    d["c4_e15"] = h["e15"]
    d["c3_gap_fig9"] = h["x400_990"] - DRAWN[990]
    d["c3_shares_990"] = 100 * shares.at(990)
    d["c6_x400_k16_2012_990"], d["c6_x400_k16_co2_990"] = 100 * k16_2012.at(990), 100 * k16_co2.at(990)
    d["c6_all2012_ratio_129"], d["c6_all2012_ratio_990"] = (all12[300.0].at(s) / all12[400.0].at(s) for s in (129, 990))
    d["c6_k13_2012_990"] = 100 * k13.at(990)
    return d


def stops(table=STOP):
    """Claims that rest on the stops (first entry: pulses, second: steady electrons)."""
    d = {"c5_stop_300": table["2015", 300.0][0], "c5_stop_400": table["2015", 400.0][0], "c5_steady_300": table["2015", 300.0][1], "c5_steady_400": table["2015", 400.0][1],
         "c6_stop_400_k16_2012": table["k16 of 2012", 400.0][0], "c6_stop_400_k16_co2": table["k16 for CO2", 400.0][0], "c6_stop_400_k14_2012": table["k14 of 2012", 400.0][0],
         "c6_ratio": table["k16 of 2012", 400.0][1] / table["k16 for CO2", 400.0][1]}
    return d


def readings(sc=SCORE, density=dens, o3=O3_RATIO):
    """Claims on the unprinted temperature."""
    return {"c1_T_12A": M.temperature_of(density["12A"]), "c1_T_12B": M.temperature_of(density["12B"]), "c2_rms_400": sc["400 K"], "c2_rms_300": sc["300 K"],
            "c2_rms_rival": sc["300 K, dose as drawn, k14 x 0.07, k16 x 1.13"], "c2_rms_r15": sc["400 K, R15 with 17.13 K"], "c2_o3_ratio": o3}


def gap_times(tt, case=CASES):
    """Claims on the march of the gap at 40 W."""
    d = tt[40.0]
    return {"c8_length_500": 100 * case[40.0].velocity(500.0) * d["tcool"], "c8_t90": d["t90"], "c8_tcool": d["tcool"], "c8_order_time": min(d["order_t90"], d["order_tcool"]), "c9_heat_gap": d["closure"]}


def gap_means(cases=CASES):
    """Claims on the steady gap."""
    t = {P: M.exact_mean_max(c)[0] for P, c in cases.items()}
    return {**{f"c7_mean_{P:.0f}": v for P, v in t.items()}, **{f"c7_stop_{P:.0f}": 100 * M.steady_conversion(C15, v) for P, v in t.items()}}


def space(d=SPACE):
    """Claims on the grid of the gap."""
    return {"c7_level": max(d["level_40"], d["level_133"]), "c7_order_max": d["order_max_40"], "c7_order_mean": d["order_mean_40"], "c7_orders_in_window": d["in_window"]}


B = {**collect(), **stops(), **readings(), **gap_times(TT), **gap_means(), **space(), "c5_rule_gap": RULE_GAP, "c5_rule_gap_printed": GAP_PRINTED, "c5_rule_gap_wide": GAP_WIDE, "c5_new_case": NEW,
     "c10_radau": RADAU, "c11_atoms": max(BASE3.atom_gap, BASE4.atom_gap), "c8_length_133": LEN[133.0, 500.0]}
CH = "chosen"
BOUNDS = {
    "c1_T_12A": dict(min=350, max=450, basis=CH, note="K at 1 atm, DIGITISED density; one pixel is 34 K"),
    "c1_T_12B": dict(min=350, max=450, basis=CH, note="the same for Fig. 12B"),
    "c2_rms_400": dict(max=1.5, basis=CH, note="rms factor on 13 DIGITISED numbers"),
    "c3_gap_fig9": dict(min=-3, max=3, basis=CH, note="points, page at 400 K minus DIGITISED Fig. 9 at 990 J/cm3"),
    "c4_ratio_129": dict(min=1.2, basis=CH, note="X at 300 K over X at 400 K, same energy per molecule"),
    "c4_ratio_990": dict(min=1.9, basis=CH, note="the same at 990 J/cm3"),
    "c5_rule_gap": dict(max=1.0, basis=CH, note="points, hand rule minus steady state, 300, 350, 400, 450 K"),
    "c5_rule_gap_printed": dict(max=1.0, basis=CH, note="points, over the sets of printed constants, 0.5 to 1 atm"),
    "c6_ratio": dict(min=3.0, basis=CH, note="stop at 400 K, k16 of 2012 over k16 for CO2, steady electrons"),
    "c7_level": dict(max=1e-3, basis=CH, note="largest relative error of T(r) on 40 cells, 40 and 133 W"),
    "c8_length_500": dict(max=5.0, basis=CH, note="cm behind the electrode to within 1 K, 40 W, 500 ml/min"),
    "c8_order_time": dict(min=0.9, max=1.1, basis="theory", note="backward Euler, three time steps"),
    "c9_heat_gap": dict(max=1e-6, basis="identity", note="heat in minus heat out minus heat stored, by construction"),
    "c10_radau": dict(max=1e-6, basis="tolerance", note="LSODA rtol 1e-9 against Radau rtol 1e-7, 35 pulses"),
    "c11_atoms": dict(max=1e-9, basis="identity", note="O atoms against twice the C atoms, by construction"),
}
for name, x in B.items():
    if name in BOUNDS:
        claims.bound(name, float(x), **BOUNDS[name])
    elif name == "c7_orders_in_window":
        claims.exact(name, int(x), margin=SPACE["margin"], min_margin=0.005, note="of 8 orders in the planned window 1.8 to 2.2: a miss")
    else:
        claims.value(name, float(x), rtol=2e-3)

# %%
same4 = {k: (STOP["2015", 400.0] if k[1] == 300.0 else v) for k, v in STOP.items()}
table1 = {k: STOP["2015", k[1]] for k in STOP}
swap = {k: (STOP["k16 of 2012", k[1]] if k[0] == "2015" else v) for k, v in STOP.items()}
base_score = dict.fromkeys(SCORE, SCORE["400 K"])
warm300k16 = run("k16 fixed at its 300 K value", 400.0)
thin = {P: replace(c, lam_factor=0.1) for P, c in CASES.items()}
weak = {P: replace(c, power=0.9 * P) for P, c in CASES.items()}
broken_atoms = M.Pulsed(replace(C15, n10=1.0), 400.0, DOSE).run(172, PHI).atom_gap
ROWS = {
    "all runs made at 400 K": lambda: {**collect(cold=BASE4, all12={300.0: ALL12[400.0], 400.0: ALL12[400.0]}), **stops(same4)},
    "same energy per volume instead of per molecule": lambda: collect(cold=VOL3),
    "300 K with k16 kept at its 400 K value": lambda: collect(cold=RUNS["frozen"]),
    "400 K with k16 kept at its 300 K value": lambda: collect(warm=warm300k16),
    "k16 of 2012 in place of Table 1": lambda: {**collect(warm=RUNS["k16 of 2012"]), **stops(swap)},
    "constants of Table 1 in every set": lambda: {**collect(k16_2012=BASE4, k16_co2=BASE4, all12={300.0: BASE3, 400.0: BASE4}, k13=BASE4, shares=BASE4), **stops(table1), **readings(sc=base_score, o3=S12[-1][3] / BASE4.y[171, 4])},
    "figures scored at 300 K": lambda: {"c2_rms_400": SCORE["300 K"]},
    "figures scored with R15 at 17.13 K": lambda: {"c2_rms_400": SCORE["400 K, R15 with 17.13 K"]},
    "figures scored with k16 for CO2": lambda: {"c2_rms_400": SCORE["400 K, k16 for CO2"]},
    "drawn density of a gas at 300 K": lambda: readings(density={"12A": M.density(300.0), "12B": M.density(300.0)}),
    "hand rule without R6": lambda: {"c5_rule_gap": rule_gaps([C15], r6=False), "c5_rule_gap_printed": rule_gaps(PRINTED, r6=False)},
    "hand rule without R6 and e + O3": lambda: {"c5_rule_gap": rule_gaps([C15], r6=False, e_o3=False), "c5_rule_gap_wide": rule_gaps([C15], r6=False, e_o3=False)},
    "new case with k16 of Table 1": lambda: {"c5_new_case": 100 * M.stop_conversion(350.0, *(C15.k(k, 350.0) for k in ("k14", "k15", "k16")))},
    "gap: flat geometry in the divergence": lambda: space(space_orders(nu=0)),
    "gap: 10 % less heat in the pymrm model only": lambda: space(space_orders(source_factor=0.9)),
    "gap: 10 % less power": lambda: gap_means(weak),
    "gap: conductivity divided by 10": lambda: {**gap_times({40.0: M.thermal_times(thin[40.0], dts=(1e-2, 5e-3, 2.5e-3), t_heat=2.5, t_cool=3.5)}),
                                                "c8_length_133": 100 * thin[133.0].velocity(500.0) * M.thermal_times(thin[133.0], dts=(2e-2, 1e-2, 5e-3), t_heat=2.5, t_cool=3.6)["tcool"]},
    "gap: last time step 0.4 instead of 0.25 ms": lambda: gap_times({40.0: M.thermal_times(CASES[40.0], dts=(1e-3, 5e-4, 4e-4))}),
    "gap: heat to the rod left out of the balance": lambda: {"c9_heat_gap": M.thermal_times(CASES[40.0], dts=(4e-3, 2e-3, 1e-3), drop_inner_wall=True)["closure"]},
    "k16 1 % higher in the Radau run only": lambda: {"c10_radau": second_route(1.01)},
    "R10 makes one O2 instead of two": lambda: {"c11_atoms": broken_atoms},
}
claims.define_rows(list(ROWS))
caught = {}
print(f"{'defect or competing reading':<50} {'claims failed':>13}   examples")
for row, make in ROWS.items():
    hits = [(n, x) for n, x in make().items() if claims.breaks(row, n, x)]
    caught.update({n: row for n, _ in hits})
    print(f"{row:<50} {len(hits):13d}   " + "; ".join(f"{n} {x:.3g}" for n, x in hits[:3]))
print(f"{len(caught)} of {len(B)} claims are failed by at least one row; open: {sorted(set(B) - set(caught)) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s)")

# %%
# The numbers typed in the opening (and in README.md) against the claims.
for literal, name in (
        ("11.6", "c4_x300_129"), ("8.8", "c4_x400_129"), ("46", "c4_x300_990"), ("21", "c4_x400_990"), ("54", "c5_stop_300"), ("21", "c5_stop_400"),
        ("34", "c6_stop_400_k16_2012"), ("8", "c6_stop_400_k16_co2"), ("1.5", "c4_ratio_15")):
    claims.says(literal, name)
assert round(129 / 7) == 18 and round(990 / 7) == 141

# %% [markdown]
# **What this page does not claim.** That the experiment, or the runs of the 2015 paper, had 400 K. That a cooler reactor would convert more: the electron constants, the discharge and the energy per pulse are held fixed here. That the temperature
# causes the measured flattening of the conversion. Why the full and the reduced curves of Fig. 9 separate. Which value of k16 or k14 is right.

# %% [markdown]
# ## What pymrm adds
#
# To the chemistry, nothing: it is a set of ordinary differential equations solved with SciPy, and the hand rule is algebra. pymrm gives the gas temperature in the gap and how fast the gas loses it behind the electrode: `construct_grad`, `construct_div`,
# `NumJac` and `newton` for the heat balance, and `checks` for the Jacobian, the orders and the crossings. The steady profile also has a closed form, so the march behind the electrode is what the solver is needed for.

# %% [markdown]
# ## Reuse
#
# - **In practice:** when these 17 reactions go into a 2D or 3D model, report the gas temperature, the pressure and the source of k14 and k16, with the third body they were printed for, beside every conversion; and run the set at the lowest and the highest gas
#   temperature that the reactor can have. With the constants printed in 2015 the choice between 300 and 400 K changes the conversion by a sixth at 25 J/cm3 (model) and by more at every higher energy; with those of 2012 much less (R4).
# - **Where will it stop?** `stop_conversion(T, k14, k15, k16)` returns the conversion at the stop from your own constants, at 300 to 450 K and 0.5 to 1 atm; outside, or for a constant that is not positive or not in cm6/s, it raises an error, and it warns when a constant is more than ten times
#   away from Table 1. It gives a level, not the conversion at your energy. It leaves out O + O + M and the thermal decay of ozone, so in strong pulses, or with a large k13, the true stop lies higher (table in R4).
# - **Another reactor gap:** `GapCase(power, r_in, r_out, length, T_wall)` with `Gap(case, n).steady()` and `thermal_times(case)`. A wider gap needs larger `dts`, `t_heat` and `t_cool` (R5 shows a rod of 10 mm); a march that ends too early raises an error. The conductivity law rests on values at 200 and 300 K and is extrapolated above.
# - **Not known here:** k14 with CO2 as the third body, how the electron constants change with temperature and with conversion, and the wall temperature of the reactor.
# - **Related pages:** `J6.10` (the thermal limit for plasma CO2 splitting) and `J6.11` (cooling of warm CO2 plasma, with more on published rate constants).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

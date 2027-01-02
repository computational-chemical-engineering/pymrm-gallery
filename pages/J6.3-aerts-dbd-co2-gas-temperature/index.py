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
# description: "Seventeen reactions for CO2 splitting in a dielectric barrier discharge, run pulse by pulse from the printed constants: how the computed conversion depends on the gas temperature and on the source of two rate constants."
# categories: [sec:J, struct:S1, struct:S4, tier:T2, data:tier4]
# date: 2026-12-28
# ---
#
# # Aerts et al. (2015): conversion in a reduced CO2 plasma chemistry depends on the gas temperature
#
# **Catalog ID:** `J6.3` · **Structures:** `S1`, `S4` · **Tier:** T2
#
# **A conversion computed with the 17 reactions of Aerts et al. (2015) for splitting CO2 in a dielectric barrier discharge (a gas gap crossed by many short sparks) depends on the gas temperature, so the temperature must be stated with it.**
# With the constants printed there and the same energy per molecule (129 J per cm3 of gas at 400 K), the set converts 11.6 % of the CO2 at 300 K and 8.8 % at 400 K, because in the warmer gas more of the O atoms burn CO back to CO2.
# At the same energy per volume, 129 J/cm3, the gas at 300 K converts 9.0 %, about as much as at 400 K.
# With the constants of O + O2 + M and O + CO + M (M is any third molecule) from the group's 2012 paper the difference at this energy nearly vanishes per molecule (12.5 and 12.2 %), but not per volume (9.6 and 12.2 %).
# State with every result the gas temperature, the source of these two constants and the basis of the energy, and use the set only up to 15 % conversion, as its authors advise: above that the curve of the 17 reactions levels off in Fig. 9 while that of their full model keeps rising.
#
# This holds for the constants printed in 2015, at 1 atm, with the electron constants (k1 to k6) the same at both temperatures and with the dose of a pulse constant after the first 5 s. All energies are per cm3 of gas at 400 K and 1 atm (at equal energy per volume: per cm3 of the gas itself), on the scale of the paper's model (7 times that of its measurements). The measured value counts a cm3 of the metered gas, whose reference temperature the paper does not print; if that is 0 to 25 °C, the model has 9 to 10 times the measured energy per molecule.
# The paper itself says that a higher gas temperature speeds up the back reaction of CO, that three-body constants differ between publications (PDF p. 8), and that O atoms made from O2 burn CO and flatten the conversion (PDF p. 9); the numbers and the comparison of temperatures are this page's.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.4"  # replaced by the release tag at publication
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
from scipy.interpolate import CubicSpline, PchipInterpolator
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
# - The 2015 paper prints no temperature for its own runs and no pressure for its model; its experiments were at atmospheric pressure (caption of Table 2, PDF p. 12). It says that "the gas temperature remains close to room temperature" and that the back reaction O + CO + M "will be less important" for that reason, "at least for not too long residence times" (PDF p. 8), and refers to papers of 2012 and 2014 for the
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
# The authors compute the electron constants (1 to 7) for pure CO2. A pulse of 60 ns comes every 0.029 s, an interpulse time the authors chose "because it yields reasonable agreement with the experiments for the conversion versus residence time" (PDF p. 16).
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
# - **CHOSEN: 17.13 in reaction 15 (Table 1 of the authors' version, PDF p. 9) is read as 17.13 kJ/mol**, so 2060 K. With 17.13 K the ozone comes out far too low (R1). Koelman et al. (2017) print the same prefactor with 2056 K.
# - **CHOSEN: 1 atm.** The 2015 paper does not print the pressure of its model. The 2012 description is for an atmospheric pressure plasma (p. 23257) and starts from 1.8e19 CO2 per cm3 (p. 23261), which is 0.98 atm at 400 K.
# - **CHOSEN: 0.75 J/cm3 per pulse.** Figs. 11 and 12 are for a SEI of 129 J/cm3 (read as the energy of the model; R1 compares Figs. 9 and 12 there) and run to 5 s, which is 172 pulses.
# - **CHOSEN: the fluence.** Up to 5 s each pulse splits, at 400 K, as much CO2 as Fig. 11 draws at that time (sum of reactions 1 to 3); after that it stays constant. The same sequence is then used in all runs, unless a line says otherwise. The electron
#   density is thus an input here. The paper computes it, and gives its decrease through attachment to oxygen as the first of two causes for the flattening of the conversion; the second is the back reaction (PDF p. 9).
# - **Same fluence means same energy per molecule.** For the experiment the paper defines the energy input as power over gas flow (Eq. E8, PDF p. 15), and the flow is set in amount of gas (mass flow controllers, p. 14); its model starts from a power density (p. 7). All energies on this page are per cm3 of the gas at 400 K and 1 atm.
# - Reactions 7 and 12 are left out: R7 takes one O2 and R12 gives it back, and CO2⁺ ends as CO + O as in R11, so together they change nothing but the electron density, which is an input here. A network with all 17 reactions agrees (rows `net_*` of the check table, 4 %).
# - **The stop** is the conversion that one more pulse no longer changes. A second, simpler form uses a steady electron density of 1e8 cm-3 at constant pressure ("steady electrons").
#
# For the gap: the geometry of PDF p. 14 (tube 16.54 mm inside, rod 13 mm, electrode 90 mm); CHOSEN are walls at 300 K, all power as uniform heat, conduction only and plug flow; ml/min are taken at 0 °C and 1 atm (the paper does not say). The highest energy efficiency in the text of the paper is 8 % (PDF p. 10; one point of Fig. 6B lies near 9 %), so at most about that share leaves as chemical energy.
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
    "k14 and k16 of 2012": replace(C15, k14=K12["k14"], k16=K12["k16"]),
    "k13 of 2012": replace(C15, k13=K12["k13"]),
    "k13 to k16 of 2012": replace(C15, **K12),
    "k16 fixed at its 400 K value": C15.frozen("k16", 400.0),
    "k16 fixed at its 300 K value": C15.frozen("k16", 300.0),
    "R15 with 17.13 K": replace(C15, k15=(8.0e-12, 0.0, 1.0, 17.13)),
    "k14 x 0.099, k16 x 1.22": C15.scaled("k14", 0.099).scaled("k16", 1.22),
}
print("k16 before exp(-1510/T), cm6/s, for CO2 as the third body where the source prints a factor:")
for s_ in ("aerts2012", "koelman2017", "vermeiren2020", "gri30", "kotov2023"):
    print(f"  {s_:14} {printed(s_, 'k16')[0]:.2e}   {OTHER.loc[(s_, 'k16'), 'place']}")
print(f"  {'aerts2015':14} {C15.k16[0]:.2e}   Table 1, PDF p. 9")
print(f"k15 at 400 K, cm3/s: Table 1 read as kJ/mol {C15.k('k15', 400.0):.2e}, 2012 paper {SETS['k13 to k16 of 2012'].k('k15', 400.0):.2e}, "
      f"Koelman et al. {replace(C15, k15=printed('koelman2017', 'k15')).k('k15', 400.0):.2e}, Table 1 with 17.13 K {SETS['R15 with 17.13 K'].k('k15', 400.0):.2e}")

# %% [markdown]
# Two notes on this list. Reaction 66 of the 2012 paper is printed as "O + CO2 + M → CO2 + M"; Koelman et al. (2017) print O + CO + M → CO2 + M with the same number and exponent, and it is read so here (the correction of 2014 does not list this reaction). Aerts et al. (2012), Aerts et al. (2015), Koelman
# et al. (2017) and Vermeiren and Bogaerts (2020) share A. Bogaerts as an author, and are called papers of the same group; GRI-Mech 3.0 and Kotov et al. (2023) come from others. The value written "k16 for CO2" is that of the 2020 paper (its constant with the factor for CO2). It equals the low-pressure limit of O + CO (+M)
# in GRI-Mech 3.0 with its factor for CO2, which Kotov et al. (2023) also take from there (their reference 29), so they are not a second source. GRI-Mech itself adds a high-pressure limit; R4 shows what it does to the constant at 1 atm and to the stop.

# %% [markdown]
# ## The data
#
# Four files with points read from the figures of the paper (tier 4: curves of a model, not measurements), the constants of the other papers, and the check values. The measured conversions (Figs. 2, 3, 6 and 8) are not used in the runs: the
# paper brings its model to them with the factor 7 on the energy, which it says "can be considered as a kind of fitting parameter" and has a physical meaning, because the sparks fill only a part of the volume (PDF p. 7). Fig. 9 also has a curve of the full model; the page does not decide why the two curves separate. The paper gives two reasons why the reduced model should not be used above 15 %: the ionization of CO and O2 and further reactions of negative ions are left out (PDF p. 8).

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
    """A pulsed run, solved once. ``dose``: 'molecule' (the common fluence), 'volume' (that times n(400)/n(300)), 'constant' (the mean of the drawn fluence over the first 5 s, from the first pulse on), 'drawn' (the rates of Fig. 11)."""
    key = (name, T, dose, n, tuple(sorted(kw.items())))
    if key not in CACHE:
        solver = M.Pulsed(SETS[name], T, DOSE, **kw)
        phi = None
        if dose != "drawn":
            drawn = run("2015", 400.0, "drawn").fluence
            phi = np.full(n, drawn[:M.N_FIG].mean()) if dose == "constant" else drawn * (1.0 if dose == "molecule" else M.density(400.0) / M.density(T))
        CACHE[key] = solver.run(n, phi)
    return CACHE[key]


C4_990_LIMIT = 1.9    # lower bound of the ratio, set beforehand, of the conversions at 990 J/cm3
BASE4, BASE3 = run("2015", 400.0, "drawn"), run("2015", 300.0)
PHI = BASE4.fluence


def pulsed_stop(name, T):
    """Conversion at which the train of equal pulses stops."""
    return M.Pulsed(SETS[name], T, DOSE).stop(PHI[-1], (BASE4 if T > 350 else BASE3).y[-1])


ENERGIES = (25, 50, 129, 300, 500, 990)
VOL3, VOL1416 = (run(name, 300.0, "volume") for name in ("2015", "k14 and k16 of 2012"))
CONST = {T: run("2015", T, "constant") for T in (300.0, 400.0)}
ALL1416 = {T: run("k14 and k16 of 2012", T) for T in (300.0, 400.0)}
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
        "300 K, 0.75 atm, dose as drawn, k14 x 0.099, k16 x 1.22": f(run("k14 x 0.099, k16 x 1.22", 300.0, "drawn", 172, p_atm=0.75)),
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
def r16_over_drawn(run_=BASE4):
    """Rate of O + CO + M of a run over the drawn rate (Fig. 11), at every point read."""
    return {t_: run_.r16[round(t_ / M.T_PULSE) - 1] / d_ for t_, d_ in ALL11}


R16 = r16_over_drawn()
print(f"the 400 K run has {sum(v > 1 for v in R16.values())} of {len(R16)} drawn rates of O + CO + M below it: {min(R16.values()):.2f} to {max(R16.values()):.1f} times")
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
say("""With the printed constants and 1 atm, 400 K returns the curves of Figs. 11 and 12 within an rms factor of <<a:.2f>> (1 is exact) and 300 K within <<b:.1f>>. The 13 numbers scored are CO, O2 and O3 at 0.5, 2 and 5 s (Fig. 12A) and the rate of O + CO + M at 0.03, 0.5, 2 and 5 s (Fig. 11), spread over the residence time; on all <<nw:d>> points read from these figures the factors are <<aw:.2f>> and <<bw:.1f>>.
The rate of O + CO + M of the 400 K run lies above <<na:d>> of the <<nt:d>> points of Fig. 11, by <<rmin:.2f>> (5 s) to <<rmax:.1f>> times (0.03 s). The CO2 density drawn in Fig. 12 is that of <<t1:.0f>> to <<t2:.0f>> K at 1 atm; one pixel of Fig. 12A is 34 K.
So the drawn runs look like runs at about 400 K and 1 atm. One rival fits as well: 300 K and <<pr:.2f>> atm, the constant of O + O2 + M multiplied by 0.099 and that of O + CO + M by 1.22, with the dose of each pulse as drawn in Fig. 11, scores <<c:.2f>> (CO2 density <<n75:.2e>> cm-3 against <<d12:.2e>> drawn in Fig. 12A). These factors are a fit made for this page, which no paper read here prints; the two papers read here that print a constant of O + O2 + M give a larger one than Table 1, not a smaller one.
**The figures alone do not exclude 300 K, if the pressure was 0.75 atm and two constants were others than printed. With the printed constants and 1 atm they are those of about 400 K, the temperature of the 2012 description; the 2015 paper does not say so.** The 2012 description speaks against the rival: 400 K, an atmospheric pressure plasma and 1.8e19 CO2 per cm3 at the start.
With reaction 15 at 17.13 K instead of 17.13 kJ/mol the drawn ozone at 5 s is <<o:.0f>> times the computed one.

Not explained: at 129 J/cm3 Fig. 12 has <<x12:.1f>> % conversion and Fig. 9 <<x9:.1f>> %. The page's run at 400 K gives <<x:.1f>> %.""",
    nw=WIDE["400 K"][1], aw=WIDE["400 K"][0], bw=WIDE["300 K"][0], a=SCORE["400 K"], b=SCORE["300 K"], c=SCORE["300 K, 0.75 atm, dose as drawn, k14 x 0.099, k16 x 1.22"], t1=min(T12.values()), t2=max(T12.values()), o=O3_RATIO, x12=100 * X12, x9=X9, x=100 * BASE4.at(129), na=sum(v > 1 for v in R16.values()), nt=len(R16), rmin=min(R16.values()), rmax=max(R16.values()), pr=0.75, n75=M.density(300.0, 0.75), d12=dens["12A"])

# %% [markdown]
# ### R2. Conversion against energy at 300 and 400 K

# %%
S = np.arange(1, 1321) * M.E_PULSE


def headline(cold, warm, stop):
    """The numbers of the comparison of two runs: conversions, ratios, and energies found as roots of an interpolant through the pulses; ``stop`` (fraction) is the level of the warm run's stop."""
    x3, x4 = PchipInterpolator(S, cold.conversion), PchipInterpolator(S, warm.conversion)

    def energy(f, level):
        found = checks.find_roots(lambda e: float(f(e)) - level, S[0], S[-1], n_scan=400)["roots"]
        return found[0] if len(found) == 1 else np.nan

    e15, e10, e8 = energy(x4, 0.15), energy(x4, 0.10), energy(x4, 0.08)
    d = {"x300_129": 100 * cold.at(129), "x400_129": 100 * warm.at(129), "x300_990": 100 * cold.at(990), "x400_990": 100 * warm.at(990),
         "e15": e15, "ratio_15": float(x3(e15)) / 0.15, "ratio_10": float(x3(e10)) / 0.10, "ratio_8": float(x3(e8)) / 0.08,
         "energy_factor": energy(x4, cold.at(129)) / 129, "e_over_stop": energy(x3, stop)}
    d.update(ratio_129=d["x300_129"] / d["x400_129"], ratio_990=d["x300_990"] / d["x400_990"])
    return d


GRI_LOW, GRI_HIGH, GRI_FACTOR = (6.02e14, 3000.0), (1.8e10, 2385.0), 3.5   # grimech30.dat, O + CO (+M) <=> CO2 (+M): lines 35 to 37; CO2 3.50


def chem_at(name, T, high=True):
    """The set of constants called ``name``; the GRI-Mech set needs the temperature, because its constant is not of the form A (T/Tref)^n exp(-E/T)."""
    if name != "GRI-Mech 3.0, both limits":
        return SETS[name]
    return replace(C15, k16=(M.falloff_three_body(T, GRI_LOW, GRI_HIGH if high else None, GRI_FACTOR), 0.0, 1.0, 0.0))


def stop_row(name, T, high=True):
    """Stop (%) of the train of pulses and with steady electrons for a set at a temperature."""
    chem = chem_at(name, T, high)
    guess = (BASE4 if T > 350 else BASE3).y[-1]
    return 100 * M.Pulsed(chem, T, DOSE).stop(PHI[-1], guess), 100 * M.steady_conversion(chem, T)


NAMES = ("2015", "k16 of 2012", "k16 of Koelman", "k16 for CO2", "GRI-Mech 3.0, both limits", "k14 of 2012", "k14 of Koelman", "k13 of 2012", "k13 to k16 of 2012")
STOP = {(n, T): stop_row(n, T) for T in (300.0, 400.0) for n in NAMES}
H = headline(BASE3, BASE4, STOP["2015", 400.0][0] / 100)


def advised_range(cold, warm):
    """The points of Fig. 9 up to 15 % of the drawn curve: how many lie nearer to the cold run, how many there are, the energy of the first that lies nearer to the warm run, and the smallest distance (points) that decides one."""
    pts = [(e, v) for e, v in DRAWN.items() if v <= 15.0]
    d = [abs(100 * cold.at(e) - v) - abs(100 * warm.at(e) - v) for e, v in pts]
    first = next((e for (e, _), x in zip(pts, d) if x > 0), np.nan)
    return sum(x < 0 for x in d), len(pts), first, min(abs(x) for x in d), pts[-1][0]


NEAR = advised_range(BASE3, BASE4)
fig, ax = plt.subplots(figsize=(8.4, 4.9))
ax.plot(S, 100 * BASE3.conversion, color=BLUE, lw=2.4, label="300 K")
ax.plot(S, 100 * BASE4.conversion, color=RED, lw=2.4, label="400 K")
ax.plot(S, 100 * VOL3.conversion, color=BLUE, lw=0.9, ls="-.", label="300 K, same energy per volume")
ax.plot(fig9["sei_model_J_cm3"], fig9["conversion_reduced_pct"], "ko", ms=4.5, mfc="none", label="drawn by Aerts et al. (Fig. 9, simplified model)")
for T_, c_ in ((300.0, BLUE), (400.0, RED)):
    v_ = STOP["2015", T_][0]
    ax.axhline(v_, color=c_, ls="--", lw=1.2)
    ax.text(995, v_ + 1.6, f"stop of the pulses at {T_:.0f} K: {v_:.0f} %", color=c_, fontsize=9, ha="right")
ax.axhline(15, color=GREY, lw=1.2, ls=":")
ax.axvspan(0, H["e15"], color=GREY, alpha=0.13, lw=0)
ax.text(H["e15"] + 8, 51.0, "up to 15 %: the range for which the paper advises the set (400 K run)", color=GREY, fontsize=8.5, ha="left")
ax.set(xlim=(0, 1000), ylim=(0, 60), xlabel="energy input in the model (J per cm$^3$ of gas at 400 K; thin line: of the gas itself)", ylabel="CO$_2$ conversion (%)", title="Same 17 reactions, same energy per molecule: 100 K changes the answer")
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
say("""The two curves separate from the start: 300 K gives <<r25:.2f>> times the conversion of 400 K at 25 J/cm3 (model), <<r1:.2f>> times at 129 and <<r9:.2f>> times at 990. To reach at 400 K what 300 K gives at 129 J/cm3 takes <<f:.2f>> times the energy; what 300 K gives from <<ec:.0f>> J/cm3 on lies above the
stop of the pulses at 400 K, so no energy reaches it. The 400 K run arrives at the 15 % limit of the paper at <<e:.0f>> J/cm3 (model; <<em:.0f>> on the measured axis), where 300 K has <<q15:.2f>> times as much; at 10 % the factor is <<q10:.2f>>.
At 129 J/cm3 the two temperatures differ by <<dd:.1f>> points, against <<d912:.1f>> points between Figs. 9 and 12 of the paper at that energy (<<x9:.1f>> and <<x12:.1f>> %).

**The comparison above is at equal energy per molecule.** The experiment fixes that energy: power divided by a flow that mass flow controllers set. A model in which the power density and the time are prescribed, as in the paper's own model (PDF p. 7), fixes the energy per volume. A model with flow, with the power density and the mass flow given, fixes the energy per molecule: the colder gas is denser and stays longer in the discharge. At equal energy per *volume* and equal number of pulses the gas at 300 K, <<n:.2f>> times denser, gets less energy per molecule, and the two curves cross between 50 and 129 J/cm3 (thin line; ratio <<v5:.2f>> at 50 and <<v:.2f>> at 129). The difference is then still a factor <<v9:.1f>> at 990.
The dose per pulse is a choice as well. If a pulse carries <<w:.1f>> J/cm3 (the same sequence, energy axis doubled) the ratio is <<w1:.2f>> at 129 and <<w9:.2f>> at 990 J/cm3: the limit of <<lim:.1f>> set beforehand for 990 J/cm3 is then missed. With a dose constant from the first pulse (the same total at 5 s) the ratios are <<k1:.2f>> and <<k9:.2f>>.

**Against the paper.** At the right end of Fig. 9 the run at 400 K is <<d:.1f>> points below the drawn curve. With the ratios R1 : R2 : R3 of Fig. 11 instead of those of Table 1 (and the dose from R2 alone) it gives <<s:.1f>> %, drawn <<dr:.1f>> %. At low energy the agreement is
poor: at 25 J/cm3 the drawn curve has <<l0:.1f>> %, the page <<l4:.1f>> % at 400 K and <<l3:.1f>> % at 300 K. Over all <<np:d>> points read from Fig. 9 the largest distance is <<m4:.1f>> points for 400 K and <<m3:.1f>> for 300 K. In the range the paper advises (the <<nr:d>> points up to <<er:.0f>> J/cm3) the run at 300 K is the nearer one at <<n3:d>> of them, and from <<f4:.0f>> J/cm3 on it is the run at 400 K; so Fig. 9 alone does not point to 400 K in that range. The energy scale of the page rests on one pair of numbers, 129 J/cm3 at 5 s, and that is where Figs. 9 and 12 differ too.""",
    l0=DRAWN[25], l4=100 * BASE4.at(25), l3=100 * BASE3.at(25), np=len(DRAWN), m4=FAR["400 K"], m3=FAR["300 K"], r25=BASE3.at(25) / BASE4.at(25), r1=H["ratio_129"], r9=H["ratio_990"], f=H["energy_factor"], e=H["e15"], em=H["e15"] / 7, q15=H["ratio_15"], q10=H["ratio_10"], n=4 / 3,
    v5=VOL3.at(50) / BASE4.at(50), v=VOL3.at(129) / BASE4.at(129), v9=VOL3.at(990) / BASE4.at(990), d=DRAWN[990] - H["x400_990"], s=100 * SHARES.at(990), dr=DRAWN[990], ec=H["e_over_stop"], dd=H["x300_129"] - H["x400_129"], d912=DRAWN[129] - 100 * X12, x9=DRAWN[129], x12=100 * X12,
    w=2 * M.E_PULSE, w1=BASE3.at(129 / 2) / BASE4.at(129 / 2), w9=BASE3.at(990 / 2) / BASE4.at(990 / 2), lim=C4_990_LIMIT, k1=CONST[300.0].at(129) / CONST[400.0].at(129), k9=CONST[300.0].at(990) / CONST[400.0].at(990),
    nr=NEAR[1], er=NEAR[4], n3=NEAR[0], f4=NEAR[2])

# %% [markdown]
# ### R3. Why the conversion stops, and a hand rule
#
# The paper gives this mechanism (PDF p. 9): more O2, so more O atoms from reaction 5, so more O + CO. It names the loss of electrons to oxygen as the other cause of the flattening; that one is not in these runs, because the dose is an input. The paper's full model does not level off in the range drawn (Fig. 9), so the stop belongs to the 17 reactions, above the 15 % for which they are advised.
#
# Electrons split O2 as well as CO2, and each O2 split gives two O atoms. An O atom has two main ways out here. It can meet O2 and make ozone (R14), and the ozone then takes up a second O atom and becomes O2 again (R15). Or it can meet CO and burn it
# back to CO2 (R16). The more CO and O2 there is, the more O atoms are made and the more of them meet CO. The paper names a third way, O + O + M (R13), as the main one (PDF p. 8); with the constants of Table 1 it takes the smaller part. The conversion stops when the CO burnt equals the CO made. The ratio $k_{16}/k_{14}$ says how the atoms divide, and it rises with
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
PSTOP = {T: 100 * pulsed_stop("2015", T) for T in TS}


def rule_gap_pulses(**kw):
    """Largest distance (points) between the hand rule and the stop of the train of pulses, 300 to 450 K."""
    return max(abs(100 * M.hand_rule(C15, T, **kw) - PSTOP[T]) for T in TS)


print("T (K)   hand rule   steady electrons   train of pulses   steady electrons at 1e6, 1e7 and 1e9 cm-3   (stop, %)")
for T in TS:
    print(f"{T:.0f} {RULE[T][0]:12.1f} {RULE[T][1]:14.1f} {PSTOP[T]:18.1f} " + "".join(f"{100 * M.steady_conversion(C15, T, ne=ne_):10.1f}" for ne_ in (1e6, 1e7, 1e9)))


def power_law(name, T):
    """d ln(stop) / d ln(k) from a change of 10 % up and down, all else equal."""
    up, down = (M.steady_conversion(C15.scaled(name, f), T) for f in (1.1, 1 / 1.1))
    return np.log(up / down) / np.log(1.21)


print("\nchange of the stop for 1 % more of each constant, in % of itself (steady electrons):")
KS = ("k1", "k2", "k3", "k4", "k5", "k6", "k8", "k9", "k10", "k13", "k14", "k15", "k16", "k17")
print("T (K) " + "".join(f"{k:>7}" for k in KS))
for T in (300.0, 400.0):
    print(f"{T:.0f}   " + "".join(f"{power_law(k, T):7.2f}" for k in KS))

# %%
RULE_GAP = max(abs(a - b) for a, b in RULE.values())
RULE_GAP_P = rule_gap_pulses()
WEAK = {ne_: 100 * M.steady_conversion(C15, 450.0, ne=ne_) for ne_ in (1e7, 1e6)}
say("""The hand rule stays within <<g:.2f>> points of the full set with steady electrons (1e8 cm-3), and within <<gp:.1f>> points of the train of pulses: at 300 K it is <<g3:.1f>> points below it (<<r3:.1f>> and <<p3:.1f>> %). It is less good in a weak discharge: at 450 K the steady electrons give <<w7:.1f>> % at 1e7 and <<w6:.1f>> % at 1e6 cm-3, against <<r4:.1f>> % from the rule.
The table of sensitivities shows which constants count: those of CO2 and O2 splitting by electrons (k1, k2, k5), and k14 and k16. The electron constants are held the same at both temperatures here; k14 and k16 carry the temperature.""",
    g=RULE_GAP, gp=RULE_GAP_P, g3=PSTOP[300.0] - RULE[300.0][0], r3=RULE[300.0][0], p3=PSTOP[300.0], w7=WEAK[1e7], w6=WEAK[1e6], r4=RULE[450.0][0])

# %% [markdown]
# ### R4. The source of k16, and of k14

# %%
ALL12 = {T: run("k13 to k16 of 2012", T) for T in (300.0, 400.0)}
K13 = run("k13 of 2012", 400.0)
LABEL = {"2015": "Table 1 (2015): 1.7e-33", "k16 of 2012": "k16 of Aerts 2012: 8.2e-34", "k16 of Koelman": "k16 of Koelman 2017: 2 x 8.2e-34", "k16 for CO2": "k16 for CO2, 2020 paper (low-pressure limit of GRI-Mech 3.0): 5.8e-33",
         "GRI-Mech 3.0, both limits": "GRI-Mech 3.0 with both limits, 1 atm of CO2",
         "k14 of 2012": "k14 of Aerts 2012", "k14 of Koelman": "k14 of Koelman 2017", "k13 of 2012": "k13 of Aerts 2012", "k13 to k16 of 2012": "k13 to k16 of Aerts 2012"}
print(f"{'stop (%)':<48}{'pulses':>14}{'steady electrons':>22}\n{'constants':<48}{'300 K':>7}{'400 K':>7}{'300 K':>13}{'400 K':>9}")
for n_, l_ in LABEL.items():
    a_, b_ = STOP[n_, 300.0], STOP[n_, 400.0]
    print(f"{l_:<48}{a_[0]:7.1f}{b_[0]:7.1f}{a_[1]:13.1f}{b_[1]:9.1f}")
Tg = np.linspace(300, 450, 31)
fig, ax = plt.subplots(figsize=(7.4, 4.0))
for n_, c_, l_ in (("k16 of 2012", "#2a9d8f", "k16 of Aerts et al. 2012"), ("2015", "k", "Table 1 (2015)"), ("k16 for CO2", "#d1780b", "k16 for CO2: 2020 paper (low-pressure limit of GRI-Mech 3.0)")):
    ax.plot(Tg, [100 * M.steady_conversion(SETS[n_], T) for T in Tg], color=c_, lw=2, label=l_)
ax.plot(Tg[::5], [100 * M.hand_rule(C15, T) for T in Tg[::5]], "ko", mfc="none", ms=5, label="hand rule, Table 1")
ax.set(xlabel="gas temperature (K)", ylabel="conversion at the stop, steady electrons (%)", ylim=(0, 75), title="The stop depends on the temperature and on whose k16 is used")
ax.legend(fontsize=8.5)
fig.tight_layout()
plt.show()
ALL = {f"x{T:.0f}_{s}": 100 * ALL12[T].at(s) for T in (300.0, 400.0) for s in (129, 990)}
print("all four constants of 2012, X at 300 and 400 K (%): " + "; ".join(f"{s} J/cm3: {ALL[f'x300_{s}']:.1f} and {ALL[f'x400_{s}']:.1f}" for s in (129, 990)))

# %%
say("""At 400 K the train of pulses stops at <<a:.0f>>, <<b:.0f>> or <<c:.0f>> % with the constant of O + CO + M of 2012, of 2015 and of 2020 (for CO2 as the third body), and at <<kq:.0f>> % with that of 2017. Koelman et al. (2017) print the number of 2012 with a factor 2 for CO2, which is within a few percent of the value of 2015.
GRI-Mech 3.0 has O + CO (+M) as a fall-off reaction (lines 35 to 37 of its file): the constant of 2020 is its low-pressure limit, and with its high-pressure limit as well the constant at 1 atm of CO2 is <<gf4:.2f>> times that of Table 1 at 400 K (<<gf3:.2f>> at 300 K), and the train of pulses stops at <<gr:.0f>> %, not at <<c:.0f>> %.
The page shows a spread; it does not say which value is right. The constant for CO2 is used here for the whole gas, although the sources give CO and O2 other factors.

The source of k14 also matters: the value of 2012 is <<k:.1f>> times that of 2015 at 400 K and lifts the stop of the pulses to <<d:.0f>> %. **With all four constants of 2012 the temperature hardly matters at 129 J/cm3 and equal energy per molecule** (<<e3:.1f>> % at 300 K, <<e4:.1f>> % at 400 K); with only k14 and k16 of 2012 the two conversions are <<f3:.1f>> and <<f4:.1f>> % (ratio <<fr:.2f>>). At equal energy per volume it does matter with these two: the gas at 300 K then converts <<fv:.1f>> %, against <<fb:.1f>> % with the constants of 2015. At 990 J/cm3 with all four, at equal energy per molecule, the two conversions are
<<g3:.0f>> and <<g4:.0f>> %. The finding at the top is therefore one about the set printed in 2015. The constant of O + O + M (k13) does next to nothing to the stop with steady electrons, but in the pulses, where the O atoms come in bursts, the value of 2012 gives <<g:.1f>> instead of <<h:.1f>> % at 990 J/cm3 and 400 K.""",
    a=STOP["k16 of 2012", 400.0][0], b=STOP["2015", 400.0][0], c=STOP["k16 for CO2", 400.0][0], kq=STOP["k16 of Koelman", 400.0][0], k=SETS["k14 of 2012"].k("k14", 400.0) / C15.k("k14", 400.0), d=STOP["k14 of 2012", 400.0][0],
    gf4=chem_at("GRI-Mech 3.0, both limits", 400.0).k("k16", 400.0) / C15.k("k16", 400.0), gf3=chem_at("GRI-Mech 3.0, both limits", 300.0).k("k16", 300.0) / C15.k("k16", 300.0), gr=STOP["GRI-Mech 3.0, both limits", 400.0][0],
    e3=ALL["x300_129"], e4=ALL["x400_129"], f3=100 * ALL1416[300.0].at(129), f4=100 * ALL1416[400.0].at(129), fr=ALL1416[300.0].at(129) / ALL1416[400.0].at(129), fv=100 * VOL1416.at(129), fb=100 * VOL3.at(129), g3=ALL["x300_990"], g4=ALL["x400_990"], g=100 * K13.at(990), h=H["x400_990"])

# %% [markdown]
# ### R5. Which temperature then? The gap between the electrodes

# %%
FLOW = 500.0   # ml/min (normal), the flow of the plots and of the claims
STOP_GAP = {P: 100 * M.steady_conversion(C15, GAPT[P][0]) for P in CASES}
WIDER = M.GapCase(power=40.0, r_in=5.0e-3)          # the rod of 10 mm, also used in the paper
T_WIDER = M.thermal_times(WIDER, dts=(4e-3, 2e-3, 1e-3), t_heat=0.8, t_cool=1.2)
LEN = {P: M.length_behind(CASES[P], TT[P], FLOW) for P in TT}                                         # gas expansion and a laminar profile
LEN_PLUG = {P: M.length_behind(CASES[P], TT[P], FLOW, expansion=False, laminar=False) for P in TT}   # plug flow at the velocity of the wall temperature
PE = {F: M.peclet(CASES[40.0], F) for F in (10.0, 50.0, FLOW)}
print("power (W)   mean T (K)   highest T (K)   pymrm mean, 40 cells   stop at the mean T, steady electrons (%)")
for P, c_ in CASES.items():
    g_ = M.Gap(c_, 40)
    print(f"{P:8.0f} {GAPT[P][0]:12.1f} {GAPT[P][1]:14.1f} {g_.mean(g_.steady()):18.1f} {STOP_GAP[P]:24.1f}")
print(f"\npower (W)   90 % of the rise after (s)   within 1 K of the wall after (s)   length at {FLOW:.0f} ml/min (cm): plug flow at the wall velocity, then with gas expansion and a laminar profile")
for P, d_ in TT.items():
    print(f"{P:8.0f} {d_['t90']:20.3f} {d_['tcool']:28.3f} {LEN_PLUG[P]:12.2f} {LEN[P]:8.2f}")
L_WIDER = M.length_behind(WIDER, T_WIDER, 1000.0)
print(f"Peclet number at 10, 50 and {FLOW:.0f} ml/min: " + ", ".join(f"{v:.2f}" for v in PE.values()))
print(f"with a rod of 10 mm at 40 W and 1000 ml/min, the highest flow of the paper (mean {T_WIDER['T_hot']:.0f} K, {T_WIDER['tcool']:.2f} s): {L_WIDER:.1f} cm")
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
r_ = np.linspace(CASES[40.0].r_in, CASES[40.0].r_out, 200)
for (P, c_), col in zip(CASES.items(), ("#e9a23b", "#d1603d", "#8c1c13")):
    g_ = M.Gap(c_, 40)
    ax[0].plot(r_ * 1e3, M.exact_profile(c_, r_), color=col, label=f"{P:.0f} W")
    ax[0].plot(g_.r_c[::3] * 1e3, 300 * g_.steady()[::3, 0], "o", color=col, ms=3.5)
    if P in TT:
        ax[1].plot(100 * c_.velocity(FLOW) * M.NU_RATIO * CubicSpline(TT[P]["t_cool"], TT[P]["T_cool"] / c_.T_wall).antiderivative()(TT[P]["t_cool"]), TT[P]["T_cool"], color=col, label=f"{P:.0f} W")
ax[0].set(xlabel="radius (mm)", ylabel="gas temperature (K)", title="Under the electrode (lines exact, dots pymrm)")
ax[1].set(xlabel="distance behind the electrode (cm)", ylabel="mean gas temperature (K)", title="Behind the electrode, 500 ml/min (expansion, laminar)")
ax[1].axhline(301, color=GREY, ls=":", lw=1)
ax[0].legend()
ax[1].legend()
fig.tight_layout()
plt.show()

# %%
say("""With conduction alone and walls at 300 K, 40 W already puts the mean gas temperature at <<a:.0f>> K and 133 W at <<b:.0f>> K; the conversion at the stop with steady electrons goes from <<sa:.0f>> to <<sb:.0f>> % between them. Behind the electrode the gas loses this heat to the walls in <<ta:.2f>> to <<tb:.2f>> s. The paper reads the gas temperature at the inlet and the outlet of the reactor, a tube of 200 mm with an electrode of 90 mm (PDF p. 14); it does not print the distance from the electrode to the detector.
**In this model a detector more than about <<l:.0f>> cm behind the electrode cannot tell how warm the gas was between the electrodes** (500 ml/min, rod of 13 mm, walls at 300 K, no conduction along the flow). The gas needs <<l40:.2f>> cm at 40 W and <<l133:.2f>> cm at 133 W to come within 1 K of the wall. The hot gas expands, which lengthens the way, and a laminar profile loses heat <<nr:.2f>> times as slowly as plug flow (Nusselt number 7.541 between two plates at constant temperature, against pi^2 for plug flow); plug flow at the velocity of the wall temperature would give <<p40:.2f>> and <<p133:.2f>> cm.
The length grows with the flow, and with a rod of 10 mm it is <<w:.1f>> cm at 1000 ml/min. No length is given for lower flows: at 10 and 50 ml/min the Peclet number is <<pe10:.2f>> and <<pe50:.1f>> (<<pe5:.0f>> at 500), so conduction along the flow, which the model leaves out, matters there.
This says nothing about how warm the gas was in the experiment: the walls may have been warmer, and part of the heat is released in thin channels. Do not read the stops in this table as predictions: the paper measured up to about 34 % at 40 W (10 ml/min) and about 25 % at 133 W (50 ml/min; Fig. 6A, PDF p. 6), more than the <<sa:.0f>> and <<sb:.0f>> % here. The gas may have been cooler than in this model, the constants may be off, or the 17 reactions may fail above the 15 % for which they are advised; the page does not decide which.""",
    w=L_WIDER, a=GAPT[40.0][0], b=GAPT[133.0][0], sa=STOP_GAP[40.0], sb=STOP_GAP[133.0], ta=TT[40.0]["tcool"], tb=TT[133.0]["tcool"], l=max(LEN.values()), l40=LEN[40.0], l133=LEN[133.0], nr=M.NU_RATIO, p40=LEN_PLUG[40.0], p133=LEN_PLUG[133.0],
    pe10=PE[10.0], pe50=PE[50.0], pe5=PE[FLOW])

# %% [markdown]
# ## Validation
#
# The limits below were fixed before this page was run, but first results were already known, so they guard against mistakes and are not a blind test.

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
    d, orders, flat = {}, [], []
    for P in (40.0, 133.0):
        case = replace(CASES[P], **defect)
        worst, mean = exact_errors(case)
        d[f"level_{P:.0f}"] = worst[1]
        for tag, e in (("max", worst), ("mean", mean)):
            o = [float(np.log2(e[0] / e[1])), float(np.log2(e[1] / e[2]))]
            d[f"order_{tag}_{P:.0f}"] = o[1]
            orders += o
        fine = exact_errors(case, ns=(320, 640))[1]
        d[f"order_mean_fine_{P:.0f}"] = float(np.log2(fine[0] / fine[1]))
        for ns in ((20, 40, 80), (320, 640)):        # constant conductivity: the same case with the power law replaced by its value at 300 K
            e = exact_errors(replace(case, lam200=case.lam300), ns)[1]
            flat += [float(np.log2(e[i] / e[i + 1])) for i in range(len(e) - 1)]
    d["constlam_dev"] = max(abs(o - 2.0) for o in flat)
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
print(f"orders inside the window 1.8 to 2.2 set beforehand: {SPACE['in_window']} of {len(SPACE['orders'])}")
print(f"order of the mean on 320 and 640 cells: {SPACE['order_mean_fine_40']:.2f} (40 W), {SPACE['order_mean_fine_133']:.2f} (133 W); with a constant conductivity every order of the mean on 20 to 640 cells is within {SPACE['constlam_dev']:.3f} of 2")


def second_route(factor=1.0):
    """LSODA against Radau over the first 35 pulses at 400 K; ``factor`` on k16 in the Radau run only."""
    other = M.Pulsed(C15.scaled("k16", factor), 400.0, DOSE, method="Radau", rtol=1e-7).run(35, PHI)
    return float(np.abs(other.conversion / BASE4.conversion[:35] - 1).max())


RADAU = second_route()
print(f"LSODA against Radau: largest relative difference in the conversion below 1e-6 (here {RADAU:.1e})")
print(f"O atoms against C atoms over 1320 pulses: gap below 1e-9 (here {max(BASE3.atom_gap, BASE4.atom_gap):.1e}); an identity of the scheme")
print(f"heat put in minus heat to the walls minus heat stored: below 1e-6 of the heat (here {max(d['closure'] for d in TT.values()):.1e}); an identity of the scheme")
print(f"orders in time of the two gap times: {TT[40.0]['order_t90']:.3f}, {TT[40.0]['order_tcool']:.3f} (backward Euler: 1)")
print(f"hand rule minus steady electrons, largest of four temperatures: {RULE_GAP:.2f} points (limit 1)")

# %%
say("""**One window set beforehand is missed.** The errors of the gap model were expected to fall with order 1.8 to 2.2, the order of the scheme in the limit of fine grids. On 20 to 80 cells only <<k:d>> of <<n:d>> orders lies there; the others are higher, up to <<m:.2f>>. On 320 to 640 cells the mean has order <<f40:.2f>> at 40 W and <<f133:.2f>> at 133 W. With a constant conductivity every order of the mean is within <<dev:.3f>> of 2 on all these grids, so the higher orders on coarse grids come from the varying conductivity. The level is met with room: <<l:.0e>> against 1e-3 on 40 cells at 133 W.

The other checks hold. The checks of atoms and heat are identities: they hold by construction and only show that nothing was typed wrongly. The independent tests are the closed form for $T(r)$, the network with ions among the check values, the integration of the steady state there, and the hand rule.""",
    k=SPACE["in_window"], n=len(SPACE["orders"]), m=max(SPACE["orders"]), l=SPACE["level_133"], f40=SPACE["order_mean_fine_40"], f133=SPACE["order_mean_fine_133"], dev=SPACE["constlam_dev"])

# %% [markdown]
# ### A rule to reuse, tried on new cases

# %%
def rule_gaps(names, temperatures=TS, pressures=(1.0,), **kw):
    """Largest distance (points) between the hand rule and the steady state over sets, temperatures and pressures."""
    return max(100 * abs(M.hand_rule(c, T, p_atm=p, **kw) - M.steady_conversion(c, T, p_atm=p)) for c in names for T in temperatures for p in pressures)


PRINTED = [SETS[n] for n in LABEL if n in SETS]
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
for bad in (dict(T=500.0), dict(k16=-1e-35), dict(k16=3.9e-47), dict(p_atm=2.0), dict(k15=4.6e-20)):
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
def collect(cold=BASE3, warm=BASE4, k16_2012=RUNS["k16 of 2012"], k16_co2=RUNS["k16 for CO2"], all12=ALL12, k13=K13, shares=SHARES, const=CONST, k1416=ALL1416, vol=(VOL3, VOL1416)):
    """Claims that rest on the pulsed runs."""
    h = headline(cold, warm, STOP["2015", 400.0][0] / 100)
    d = {f"c4_{k}": h[k] for k in ("x300_129", "x400_129", "x300_990", "x400_990", "ratio_129", "ratio_990", "ratio_15", "ratio_10", "energy_factor")}
    d["c4_e15"], d["c4_diff_129"], d["c4_e_over_stop"] = h["e15"], h["x300_129"] - h["x400_129"], h["e_over_stop"]
    d["c4_ratio_129_dose15"], d["c4_ratio_990_dose15"] = (cold.at(e / 2) / warm.at(e / 2) for e in (129, 990))          # a pulse of 1.5 J/cm3
    d["c4_ratio_129_const"], d["c4_ratio_990_const"] = (const[300.0].at(e) / const[400.0].at(e) for e in (129, 990))   # dose constant from the first pulse
    d["c4_near300_n"] = advised_range(cold, warm)[0]
    d["c6_k1416_x300_129"], d["c6_k1416_x400_129"] = (100 * k1416[T].at(129) for T in (300.0, 400.0))
    d["c6_k1416_ratio_129"] = k1416[300.0].at(129) / k1416[400.0].at(129)
    d["c4_vol_x300_129"], d["c6_k1416_vol_x300_129"] = (100 * v.at(129) for v in vol)      # equal energy per volume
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
         "c6_stop_400_k16_koelman": table["k16 of Koelman", 400.0][0], "c6_stop_400_gri_both": table["GRI-Mech 3.0, both limits", 400.0][0],
         "c6_ratio": table["k16 of 2012", 400.0][1] / table["k16 for CO2", 400.0][1]}
    return d


def readings(sc=SCORE, density=dens, o3=O3_RATIO, run_=BASE4):
    """Claims on the unprinted temperature."""
    return {"c2_r16_above": sum(v > 1 for v in r16_over_drawn(run_).values()), "c3_fig9_minus_fig12": DRAWN[129] - 100 * S12[-1][1] / density["12A"],"c1_T_12A": M.temperature_of(density["12A"]), "c1_T_12B": M.temperature_of(density["12B"]), "c2_rms_400": sc["400 K"], "c2_rms_300": sc["300 K"],
            "c2_rms_rival": sc["300 K, 0.75 atm, dose as drawn, k14 x 0.099, k16 x 1.22"], "c2_rms_r15": sc["400 K, R15 with 17.13 K"], "c2_o3_ratio": o3}


def gap_times(tt, case=CASES):
    """Claims on the march of the gap at 40 W."""
    d = tt[40.0]
    return {"c8_length_500": M.length_behind(case[40.0], d, FLOW, expansion=False, laminar=False), "c8_length_laminar_40": M.length_behind(case[40.0], d, FLOW), "c8_t90": d["t90"], "c8_tcool": d["tcool"], "c8_order_time": min(d["order_t90"], d["order_tcool"]), "c9_heat_gap": d["closure"]}


def gap_means(cases=CASES):
    """Claims on the steady gap."""
    t = {P: M.exact_mean_max(c)[0] for P, c in cases.items()}
    return {**{f"c7_mean_{P:.0f}": v for P, v in t.items()}, **{f"c7_stop_{P:.0f}": 100 * M.steady_conversion(C15, v) for P, v in t.items()}}


def space(d=SPACE):
    """Claims on the grid of the gap."""
    return {"c7_level": max(d["level_40"], d["level_133"]), "c7_order_max": d["order_max_40"], "c7_order_mean": d["order_mean_40"], "c7_orders_in_window": d["in_window"],
            "c7_order_mean_fine_40": d["order_mean_fine_40"], "c7_order_mean_fine_133": d["order_mean_fine_133"], "c7_constlam_order_dev": d["constlam_dev"]}


B = {**collect(), **stops(), **readings(), **gap_times(TT), **gap_means(), **space(), "c5_rule_gap": RULE_GAP, "c5_rule_gap_printed": GAP_PRINTED, "c5_rule_gap_wide": GAP_WIDE, "c5_new_case": NEW,
     "c10_radau": RADAU, "c11_atoms": max(BASE3.atom_gap, BASE4.atom_gap), "c8_length_133": LEN_PLUG[133.0], "c8_length_laminar_133": LEN[133.0], "c5_rule_gap_pulses": RULE_GAP_P}
CH = "chosen"
BOUNDS = {
    "c1_T_12A": dict(min=350, max=450, basis=CH, note="K at 1 atm, DIGITISED density; one pixel is 34 K"),
    "c1_T_12B": dict(min=350, max=450, basis=CH, note="the same for Fig. 12B"),
    "c3_gap_fig9": dict(min=-3, max=3, basis=CH, note="points, page at 400 K minus DIGITISED Fig. 9 at 990 J/cm3"),
    "c4_ratio_129": dict(min=1.2, basis=CH, note="X at 300 K over X at 400 K, same energy per molecule"),
    "c4_ratio_990": dict(min=C4_990_LIMIT, basis=CH, note="the same at 990 J/cm3"),
    "c5_rule_gap": dict(max=1.0, basis=CH, note="points, hand rule minus steady state, 300, 350, 400, 450 K"),
    "c5_rule_gap_printed": dict(max=1.0, basis=CH, note="points, over the sets of printed constants, 0.5 to 1 atm"),
    "c6_ratio": dict(min=3.0, basis=CH, note="stop at 400 K, k16 of 2012 over k16 for CO2, steady electrons"),
    "c7_level": dict(max=1e-3, basis=CH, note="largest relative error of T(r) on 40 cells, 40 and 133 W"),
    "c5_rule_gap_pulses": dict(max=1.0, basis=CH, note="points, hand rule minus the stop of the train of pulses, 300, 350, 400, 450 K"),
    "c7_constlam_order_dev": dict(max=0.02, basis="theory", note="largest distance of an order of the mean from 2 with a constant conductivity, 20 to 640 cells"),
    "c8_order_time": dict(min=0.9, max=1.1, basis="theory", note="backward Euler, three time steps"),
    "c9_heat_gap": dict(max=1e-6, basis="identity", note="heat in minus heat out minus heat stored, by construction"),
    "c10_radau": dict(max=1e-6, basis="tolerance", note="LSODA rtol 1e-9 against Radau rtol 1e-7, 35 pulses"),
    "c11_atoms": dict(max=1e-9, basis="identity", note="O atoms against twice the C atoms, by construction"),
}
EXACT = {"c4_near300_n": (NEAR[3], "points of Fig. 9 up to 15 % that lie nearer to the 300 K run; margin: smallest distance difference in points"),
         "c2_r16_above": (min(abs(v - 1) for v in R16.values()), "points of Fig. 11 below the rate of the 400 K run; margin: smallest distance of the ratio from 1")}
for name, x in B.items():
    if name in BOUNDS:
        claims.bound(name, float(x), **BOUNDS[name])
    elif name in EXACT:
        claims.exact(name, int(x), margin=EXACT[name][0], min_margin=0.05, note=EXACT[name][1])
    elif name == "c7_orders_in_window":
        claims.exact(name, int(x), margin=SPACE["margin"], min_margin=0.005, note="of 8 orders in the window 1.8 to 2.2 set beforehand: a miss")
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
def thin_gaps():
    """Claims on the march behind the electrode with a conductivity ten times too small."""
    t40 = M.thermal_times(thin[40.0], dts=(1e-2, 5e-3, 2.5e-3), t_heat=2.5, t_cool=3.5)
    t133 = M.thermal_times(thin[133.0], dts=(2e-2, 1e-2, 5e-3), t_heat=2.5, t_cool=3.6)
    return {**gap_times({40.0: t40}), "c8_length_133": M.length_behind(thin[133.0], t133, FLOW, expansion=False, laminar=False), "c8_length_laminar_133": M.length_behind(thin[133.0], t133, FLOW)}


ROWS = {
    "all runs made at 400 K": lambda: {**collect(cold=BASE4, all12={300.0: ALL12[400.0], 400.0: ALL12[400.0]}, const={300.0: CONST[400.0], 400.0: CONST[400.0]}, k1416={300.0: ALL1416[400.0], 400.0: ALL1416[400.0]}, vol=(BASE4, ALL1416[400.0])), **stops(same4)},
    "sensitivity: same energy per volume instead of per molecule": lambda: collect(cold=VOL3),
    "equal energy per volume with the dose left per molecule": lambda: collect(vol=(BASE3, ALL1416[300.0])),
    "300 K with k16 kept at its 400 K value": lambda: collect(cold=RUNS["frozen"]),
    "400 K with k16 kept at its 300 K value": lambda: collect(warm=warm300k16),
    "k16 of 2012 in place of Table 1": lambda: {**collect(warm=RUNS["k16 of 2012"]), **stops(swap)},
    "constants of Table 1 in every set": lambda: {**collect(k16_2012=BASE4, k16_co2=BASE4, all12={300.0: BASE3, 400.0: BASE4}, k13=BASE4, shares=BASE4, k1416={300.0: BASE3, 400.0: BASE4}, vol=(VOL3, VOL3)), **stops(table1), **readings(sc=base_score, o3=S12[-1][3] / BASE4.y[171, 4])},
    "figures scored at 300 K": lambda: {"c2_rms_400": SCORE["300 K"], "c2_r16_above": readings(run_=BASE3)["c2_r16_above"]},
    "figures scored with R15 at 17.13 K": lambda: {"c2_rms_400": SCORE["400 K, R15 with 17.13 K"]},
    "figures scored with k16 for CO2": lambda: {"c2_rms_400": SCORE["400 K, k16 for CO2"]},
    "drawn density of a gas at 300 K": lambda: readings(density={"12A": M.density(300.0), "12B": M.density(300.0)}),
    "hand rule without R6": lambda: {"c5_rule_gap": rule_gaps([C15], r6=False), "c5_rule_gap_printed": rule_gaps(PRINTED, r6=False), "c5_rule_gap_pulses": rule_gap_pulses(r6=False)},
    "hand rule without R6 and e + O3": lambda: {"c5_rule_gap": rule_gaps([C15], r6=False, e_o3=False), "c5_rule_gap_wide": rule_gaps([C15], r6=False, e_o3=False), "c5_rule_gap_pulses": rule_gap_pulses(r6=False, e_o3=False)},
    "GRI-Mech 3.0 with its high-pressure limit left out": lambda: stops({**STOP, **{("GRI-Mech 3.0, both limits", T): stop_row("GRI-Mech 3.0, both limits", T, high=False) for T in (300.0, 400.0)}}),
    "new case with k16 of Table 1": lambda: {"c5_new_case": 100 * M.stop_conversion(350.0, *(C15.k(k, 350.0) for k in ("k14", "k15", "k16")))},
    "gap: flat geometry in the divergence": lambda: space(space_orders(nu=0)),
    "gap: 10 % less heat in the pymrm model only": lambda: space(space_orders(source_factor=0.9)),
    "gap: 10 % less power": lambda: gap_means(weak),
    "gap: conductivity divided by 10": lambda: thin_gaps(),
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
for literal, name in (("11.6", "c4_x300_129"), ("8.8", "c4_x400_129"), ("12.5", "c6_k1416_x300_129"), ("12.2", "c6_k1416_x400_129"), ("9.0", "c4_vol_x300_129"), ("9.6", "c6_k1416_vol_x300_129")):
    claims.says(literal, name)

# %% [markdown]
# **What this page does not claim.** That the experiment, or the runs of the 2015 paper, had 400 K. That a cooler reactor would convert more: the electron constants, the discharge and the energy per pulse are held fixed here. That the temperature
# causes the measured flattening of the conversion. Why the full and the reduced curves of Fig. 9 separate (the paper names two reasons why the reduced model should not be used above 15 %: PDF p. 8). That the stops of R5 are predictions of the experiment. Which value of k16 or k14 is right.

# %% [markdown]
# ## What pymrm adds
#
# To the chemistry, nothing: it is a set of ordinary differential equations solved with SciPy, and the hand rule is algebra. pymrm gives the gas temperature in the gap and how fast the gas loses it behind the electrode: `construct_grad`, `construct_div`,
# `NumJac` and `newton` for the heat balance, and `checks` for the Jacobian, the orders and the crossings. The steady profile also has a closed form, so the march behind the electrode is what the solver is needed for.

# %% [markdown]
# ## Reuse
#
# - **In practice:** when these 17 reactions go into a 2D or 3D model, report the gas temperature, the pressure, the basis of the energy (per molecule or per volume) and the source of k14 and k16, with the third body they were printed for, beside every conversion; and run the set at the lowest and the highest gas
#   temperature that the reactor can have. With the constants printed in 2015 and equal energy per molecule, the choice between 300 and 400 K changes the conversion by a sixth at 25 J/cm3 (model, per cm3 of gas at 400 K) and by more at the higher energies tried; at equal energy per volume the gas at 300 K converts less at 25 J/cm3, about as much at 129 J/cm3 and more above it (R2). With the constants of 2012 and equal energy per molecule the change is much smaller at 129 J/cm3; at equal energy per volume it is not: the gas at 300 K then converts less (R4).
# - **Where will it stop?** `stop_conversion(T, k14, k15, k16)` returns the conversion at the stop of the pulses from your own constants, at 300 to 450 K and 0.5 to 1 atm; outside, or for a constant that is not positive or not in cm6/s (k15: cm3/s), it raises an error, and it warns when a constant is more than ten times
#   away from Table 1. It gives a level, not the conversion at your energy. It leaves out O + O + M and the thermal decay of ozone, so in strong pulses, or with a large k13, the true stop lies higher (table in R4), and in a weak discharge it lies lower (R3).
# - **Another reactor gap:** `GapCase(power, r_in, r_out, length, T_wall)` (in W, m and K; a gap that can only be in other units, such as mm or degrees C, is refused) with `Gap(case, n).steady()`, `thermal_times(case)` and `length_behind(case, thermal_times(case), ml_min)`. A wider gap needs larger `dts`, `t_heat` and `t_cool` (R5 shows a rod of 10 mm); a march that ends too early raises an error. `length_behind` leaves out conduction along the flow and takes ml/min at 0 °C and 1 atm (CHOSEN): use it where `peclet(case, ml_min)` is well above 1 (18 at 500 ml/min here); at 10 ml/min it is several times too short. The conductivity law rests on values at 200 and 300 K and is extrapolated above.
# - **Not known here:** k14 with CO2 as the third body, how the electron constants change with temperature and with conversion, and the wall temperature of the reactor.
# - **Related pages:** `J6.10` (the thermal limit for plasma CO2 splitting) and `J6.11` (cooling of warm CO2 plasma, with more on published rate constants).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

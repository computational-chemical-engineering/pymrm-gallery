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
# title: "CO2 absorption into aqueous piperazine: a rate constant and the CO2 properties that belong to it"
# description: "Two published rate constants of CO2 with piperazine, each with its own CO2 diffusivity and solubility and with those of the other paper, against printed absorption fluxes; and a film calculation of what the reversibility of the reaction does at 40 °C."
# categories: [sec:C, struct:S3, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # CO2 absorption into aqueous piperazine: a rate constant and the CO2 properties that belong to it
#
# **Catalog ID:** `C2.25` · **Structures:** `S3` · **Tier:** T1
#
# **A rate constant for CO2 with piperazine is only meaningful together with the CO2 diffusivity and solubility it was
# derived with, because a flux in the fast-reaction regime fixes only a combination of the three. For the fluxes that
# Derks et al. (2006) measured into fresh solution at 20 to 30 °C and up to 36 mbar CO2, and with their printed mass
# transfer coefficients, the constant printed by Bishnoi and Rochelle (2000) gives the mean of every series within 9 %
# with the properties of water that they used, and 10 % or more too low with those of the solution. The runs do not show
# which properties are right: refitted with a gas-film coefficient 10 % lower, their constant fits equally well with
# both. At 40 °C and up to 61 mbar both constants, each with its own properties, give on average 11 and 14 % more flux
# than was measured; the reversibility of the reaction explains only a small part of that, and the cause of the rest is
# not established.**
#
# Derks et al. made the comparison behind this before: they plot the product of rate constant and diffusivity instead of
# the constant, "to avoid the comparison being influenced too much by the used estimation method for the diffusion
# coefficients" (p. 6849), find their data "well in line" with those of Bishnoi and Rochelle, and name the exception,
# "the data at 313 K". This page puts both constants through one model of the printed fluxes and gives the sizes.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.6"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.25-co2-piperazine-rate-constant-properties"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_coefficient_matrix, newton,
# compute_boundary_values, checks.find_roots; here checks.check_jacobian.
import contextlib
import io
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import checks
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M
from model import BASE, Config

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(text))


# %% [markdown]
# ## Background
#
# Piperazine reacts fast with CO2 and speeds up the absorption of CO2 in amine solutions. Its rate constant is
# measured by absorbing CO2 into a solution and dividing the transport out of the flux, and for that the solubility and the
# diffusivity of unreacted CO2 in the solution are needed. They cannot be measured with CO2 itself, because it reacts.
#
# - **Bishnoi and Rochelle (2000)** use a wetted-wall column with 0.2 and 0.6 M piperazine at 7 to 195 Pa of CO2 at the
#   interface, and the diffusivity and Henry constant of CO2 *in water* (p. 5532). They print the constant as
#   53,700 m³/(kmol s) at 25 °C.
# - **Derks et al. (2006)** use a stirred cell with 0.6, 1.0 and 1.5 M at 2.5 to 477 mbar, and properties *of the solution*,
#   converted from those of N2O, a gas that resembles CO2 but does not react.
#
# In the fast-reaction (pseudo-first-order) limit the flux is $J = \sqrt{k_2 c D}\,m P/(RT)$. A measured flux then fixes only
# the product $k_2 D m^2$; that is textbook, and it is why the two constants cannot be compared, or used, without the
# properties behind them. The question here is how large the effect is on measured fluxes, also where neither the limit
# nor the conditions of the first paper hold.

# %% [markdown]
# ## The published model
#
# Overall reaction: CO2 + 2 PZ ⇌ PZCOO⁻ + PZH⁺, with the rate $k_2$[PZ]([CO2] - [CO2]$_{eq}$), first order in each
# (both papers). Equation numbers are those of Derks et al. unless marked BR (Bishnoi and Rochelle) or J (Jassim et al.
# 2007, who print the relations for N2O and CO2 in water that Derks et al. only cite).
#
# | Quantity | Equation | Source | Code |
# |---|---|---|---|
# | Flux | $J = k_L E\, m P/(RT)$ | Eq. 7 | `absorption_flux` |
# | Hatta number | $Ha = \sqrt{k_2 c D}/k_L$ | Eq. 8 | `Ha` |
# | Ceiling of $E$, irreversible | $E_\infty = 1/r + r c/(2 c_i)$, $r = \sqrt{D_{PZ}/D}$, $c_i = mP/(RT)$ | Eq. 10 | `einf_irreversible` |
# | Enhancement factor | $E = -q + \sqrt{q^2 + 2 q E_\infty + 1}$, $q = Ha^2/(2(E_\infty - 1))$ | Eq. 13 (DeCoursey) | `decoursey` |
# | Ceiling, reversible | $E_\infty = 1 + r C_i/c_i$ with $C_i^2 = K c_i (c - 2C_i)^2$ | Eqs. B.3 to B.6 | `einf_reversible` |
# | CO2 in water | $D = 0.0240\,e^{-2122/T}$ cm²/s, $H = 1.7107\times10^7 e^{-1886.1/T}$ atm cm³/mol | BR Eqs. 4, 5 | `water_properties` |
# | N2O to CO2 | the ratios in water of $D$ and of $H$ | J Eqs. 17 to 22 | `n2o_to_co2` |
# | Constant 1 | 5.37e4 m³/(kmol s) at 25 °C, 3.36e4 kJ/kmol | BR Eq. 23 | `k2_bishnoi` |
# | Constant 2 | 70 m³/(mol s) at 25 °C, activation temperature 4.1e3 K | abstract | `k2_derks` |
#
# Derks et al. point out that Eq. 13 was derived for Danckwerts' surface renewal model, while their ceiling, Eq. 10, comes from
# the penetration model (p. 6840). The flux table below uses the two together, as they do.
#
# **The film (worked out on this page).** The approximate route of Derks et al. puts reversibility into the ceiling only. The film
# equations keep it where the reaction runs. With $y$ = [CO2]/$c_i$, $z$ = CO2 absorbed per mole of piperazine and
# $x$ = distance over film thickness:
#
# $$ y'' = Ha^2 (1-2z)\,(y - y_{eq}), \qquad r z'' = -\frac{c_i}{c}\, y'', \qquad y_{eq} = \frac{z^2}{K c_i (1-2z)^2} $$
#
# with $y(0)=1$, $z'(0)=0$ (piperazine does not evaporate), $y(1)=z(1)=0$ (unloaded bulk) and $E=-y'(0)$. The ratio $r$ is the
# square root of $D_{PZ}/D$, the step by which Derks et al. go from their Eq. B.2 to Eq. B.6; the film ceiling is then
# $1 + r c/(2c_i)$. For $Ha \gg 1$ the reaction layer is thin and one line replaces the film:
#
# $$ E = Ha\sqrt{1-2z_i}\,\bigl(1-y_{eq}(z_i)\bigr), \qquad z_i = \frac{c_i (E-1)}{r c} $$

# %% [markdown]
# ## Parameters and assumptions
#
# - Per series, printed by Derks et al.: $m$ and $D$ of N2O (Table 6), $k_L$ and $D_{PZ}$ (Table 7). $D_{PZ}$ is their estimate
#   from the diffusivity of another amine, MDEA. At 30 and 40 °C they took $m$ and $D$ from Sun et al. (2005); at 20 and
#   25 °C they took $m$ from Derks et al. (2005b) and estimated $D$ from the viscosity, an estimate that lies up to 8.8 % below
#   the measured values they compare it with (30 °C, Table A.2).
# - The equilibrium constant is that of their Table 2, 8.0e4 at 25 °C and 2.2e4 at 40 °C (printed in m⁻¹, that is per molal, and used as m³/kmol,
#   as in their Appendix B). CHOSEN: van 't Hoff between and beyond the two temperatures.
# - **Runs.** Derks et al. keep the runs with $E_\infty > 1.2\,E$ (p. 6845), "therewith excluding data with a low sensitivity towards
#   the kinetics". The same rule is used here for all four sets, always with their printed properties.
# - **Mean.** CHOSEN: predicted over measured flux, averaged per series as a logarithm (geometric mean). A root mean square
#   over series is that of these logarithms.
# - All piperazine species share one diffusivity, the solution is unloaded and the interface is at equilibrium with the gas. The
#   rate uses the total piperazine in the bulk (Derks et al. do; for Bishnoi and Rochelle it is the reading that gives their Table 5).

# %% [markdown]
# ## The data
#
# Printed tables only, no digitised point: the 158 runs of Derks et al. (Tables 3 to 5), their Tables 6 to 9, and Table 4 (23 runs)
# and Table 5 of Bishnoi and Rochelle. Derks et al. was read from a university repository copy.
#
# Not used: four more fluxes at loadings of 0.29 to 0.67 in Table 7 of Bishnoi and Rochelle (p. 5541), where they report that
# their equation underestimates the flux; their solubility and NMR data; and the runs of Derks et al. with protonated
# piperazine. Derks et al. also compare with Sun et al. (2005), whose constants lie much lower (p. 6849); that paper was
# not consulted. Table 15 of Derks et al. lists 59 for Bishnoi and Rochelle, who print 53.7; a footnote says that some
# constants there were extrapolated from other temperatures.

# %%
DATA = {"runs": load_data("derks2006-tables3-5.csv", page=PAGE), "table": load_data("derks2006-tables6-9.csv", page=PAGE),
        "bishnoi": load_data("bishnoi2000-table4.csv", page=PAGE), "table5": load_data("bishnoi2000-table5.csv", page=PAGE)}
for name in ("derks2006-tables3-5.csv", "bishnoi2000-table4.csv"):
    print(cite_data(load_meta(name, page=PAGE)))
print({k: len(v) for k, v in DATA.items()})

# %% [markdown]
# ## PyMRM implementation
#
# `ReactiveFilm` holds the two fields $y$ and $w = 2z$ in the layout `(n_x, 2)`. The diffusion operator is built once from
# `construct_grad` and `construct_div`; the reaction couples the two fields in a cell, and its exact Jacobian is placed with
# `construct_coefficient_matrix`. An exact Jacobian is used because $y$ falls to about $e^{-Ha}$ in the bulk, far below the fixed
# step of a differenced one. $E$ and $z_i$ are read at the face with `compute_boundary_values`. The reaction layer is about
# $1/Ha$ thick, a few thousandths of the film, so the cell faces follow $x = \sinh(bs)/\sinh(b)$ with $b = \operatorname{arcsinh}(6 Ha)$.
# Every reported $E$ is the Richardson limit of two grids.
#
# The page's functions must first reproduce a table of independent check values. Its film rows come from a collocation solve of a
# one-equation form; the rows on fluxes, constants and ceilings follow the same algebra as the page and guard the coding only.

# %%
B = {}
for name, study in M.STUDIES.items():
    B[name] = study(DATA)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(DATA), page=PAGE)
print(f"{len(CHECK)} check values reproduced, each within its tolerance")
SERIES = B["flux"]["_series"]
LABEL = [f"{T} °C {c} M" for T, c in SERIES]
warm = SERIES[M.WARM]
film = M.ReactiveFilm(491.0, warm.c, warm.interface(640.0), warm.r, warm.K, 60)
jac = checks.check_jacobian(film.residual, 0.9 * film.initial_guess() + 0.01)
assert jac["ok"]
print("exact Jacobian against central differences: relative mismatch below 1e-6", jac["max_rel_error"] < 1e-6)

# %% [markdown]
# ## Results
#
# ### R1. The printed reductions rebuilt
#
# Before the constants are exchanged, the page's reading of both papers has to give their own tables.

# %%
kov, einf, ratio = B["tables"]["_tables"]
q = DATA["table"]
print("Derks et al., page over print      " + "".join(f"{x:>12}" for x in LABEL))
print("k_ov, Table 6 (Eq. 12)             " + "".join(f"{x:12.3f}" for x in kov))
print("E_inf, Table 7 (Eq. 10)            " + "".join(f"{x:12.3f}" for x in einf))
print("runs with E_inf > 1.2 E            " + "".join(f"{int(s.used.sum()):12d}" for s in SERIES.values()))
print("runs printed in Table 8            " + "".join(f"{n:12d}" for n in q["N_table8"]))
print("k_ov with/without reversibility:")
print("  approximate route, this page     " + "".join(f"{x:12.3f}" for x in ratio[:, 0]))
print("  printed, Table 9                 " + "".join(f"{x:12.3f}" for x in ratio[:, 1]))
k5, k25, act = B["tables"]["_table5"]
print("\nBishnoi and Rochelle, Table 5, 1e4 m3/(kmol s): page", np.round(k5 / 1e4, 2), " print", DATA["table5"]["k2_1e4_m3_kmol_s"].to_numpy())
print(f"Arrhenius fit of the page's four constants: {k25:.3g} m3/(kmol s) at 25 C and {act / 1e3:.1f} kJ/mol (Eq. 23: 5.37e4 and 33.6)")
same = int((np.array([s.used.sum() for s in SERIES.values()]) == q["N_table8"].to_numpy()).sum())
off = int(np.abs(np.array([s.used.sum() for s in SERIES.values()]) - q["N_table8"].to_numpy()).max())
say(f"Tables 6 and 7 come out within 1 % (here {B['tables']['c3_table6_dev']:.2f} and {B['tables']['c3_table7_dev']:.2f} %), the ratios of "
    f"Table 9 within 0.015 (here {B['tables']['c3_table9_gap']:.4f}), and Table 5 of Bishnoi and Rochelle with a root mean square of {B['tables']['c3_table5_rms']:.1f} %. "
    f"The run rule gives the printed number of runs in {same} of 8 series and differs by at most {off} in the others.")

# %% [markdown]
# ### R2. Two constants, two property sets, eight flux series
#
# Four sets: each constant with its own CO2 properties (matched) and with those of the other paper (mixed). Only $k_2$ and the pair
# ($D$, $m$) change; $k_L$, $D_{PZ}$ and the runs stay.

# %%
F, RMS = B["flux"]["_flux"], B["flux"]["_rms"]
NAMES = {"BRown": "Bishnoi k2, water", "DKown": "Derks k2, solution", "BRk2_DKprops": "Bishnoi k2, solution", "DKk2_water": "Derks k2, water"}
print("mean flux, predicted over measured, minus 1, in %")
print(" " * 24 + "".join(f"{x:>12}" for x in LABEL[:7]) + "   rms of 7 |" + f"{LABEL[7]:>12}")
for k, v in F.items():
    print(f"{NAMES[k]:<24}" + "".join(f"{x:+12.1f}" for x in v[:7]) + f"{RMS[k]:11.1f} |{v[7]:+12.1f}")
n7, n8 = sum(int(s.used.sum()) for k, s in SERIES.items() if k != M.WARM), B["flux"]["c4_n_runs"]
print(f"runs: {n7} in the seven series, {n8} with 40 C, of {len(DATA['runs'])} (rule of Derks et al., E_inf > 1.2 E)")
print("\n20 to 30 C, rms of ln in %" + f"{'runs inside the rule':>30}{'all runs':>30}")
print(f"{'set':<28}" + 2 * f"{'7 series means':>15}{'run by run':>15}")
for k, tag in (("BRown", "BR"), ("DKown", "DK"), ("BRk2_DKprops", "BRmix"), ("DKk2_water", "DKmix")):
    print(f"{NAMES[k]:<28}{RMS[k]:15.1f}{B['flux']['c5_run_' + tag]:15.1f}{B['flux']['c5_all_' + tag]:15.1f}{B['flux']['c5_run_all_' + tag]:15.1f}")
print("property factor sqrt(D m^2 / (D m^2 of water)):", np.round([M.convert_k2(1.0, s.D, s.m, *M.water_properties(s.T)) ** 0.5 for s in SERIES.values()], 2))

# %%
STYLE = {"BRown": ("C0", "o", "full"), "DKown": ("C1", "s", "full"), "BRk2_DKprops": ("C0", "o", "none"), "DKk2_water": ("C1", "s", "none")}
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.1), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
for i, (k, v) in enumerate(F.items()):
    col, mk, fs = STYLE[k]
    ax[0].plot(np.arange(8) + 0.09 * (i - 1.5), v, mk, color=col, fillstyle=fs, label=NAMES[k])
ax[0].axhline(0, color="k", lw=0.8)
ax[0].set_xticks(range(8), [x.replace(" °C ", " °C\n") for x in LABEL], fontsize=8)
ax[0].set_ylabel("mean flux, predicted minus measured, %")
ax[0].set_title("Filled: matched pair; open: mixed pair", fontsize=10)
ax[0].legend(fontsize=8)
for a, key in zip(ax[1:], ((25, 1.0), M.WARM)):
    s = SERIES[key]
    P = np.geomspace(s.P.min() * 0.9, s.P.max() * 1.1, 100)
    a.loglog(s.P[s.used] / 100, s.J[s.used] * 1e6, "ko", ms=4, label="measured, used")
    a.loglog(s.P[~s.used] / 100, s.J[~s.used] * 1e6, "kx", ms=5, label="measured, outside the rule")
    for k, (k2, w) in M.SETS.items():
        a.loglog(P / 100, s.predicted(k2(s.T), w, P) * 1e6, "-" if "own" in k else ":", color=STYLE[k][0], label=NAMES[k])
    a.set_xlabel("CO2 pressure, mbar")
    a.set_ylabel("flux, mmol/(m² s)")
    ticks = [y for y in (1, 2, 3, 5, 10) if y < 1.2e6 * s.J.max()]
    a.set_yticks(ticks, [str(y) for y in ticks])
    a.set_yticks([], minor=True)
    a.set_title(f"{key[0]} °C, {key[1]} M", fontsize=10)
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %% [markdown]
# **How to read the table.** Only the row "Bishnoi k2, water" is a prediction: that constant was measured in another apparatus, at
# other pressures and at 0.2 and 0.6 M. The constant of Derks et al. was obtained from the runs at 20 to 30 °C;
# they left the point at 40 °C out of the fit (p. 6850). Their activation temperature also
# rests on other data: the line in their Fig. 6 "neglects the data of Sun et al. (2005)", so it is read here as including the points of
# Bishnoi and Rochelle.

# %%
f = B["flux"]
say(f"**What the runs do not decide.** Bishnoi and Rochelle state that their gas-film correlation matches measurements within 10 % (p. 5534), and "
    f"the gas film holds 30 to 55 % of their resistance (p. 5532). Refitted with a gas-film coefficient 10 % lower or higher, the constant of Bishnoi "
    f"and Rochelle moves the series means at 20 to 30 °C by up to {f['c4_kg_shift']:.1f} points ({f['c4_kg_shift_06']:.1f} if only their 0.6 M series "
    f"are fitted). That is comparable with the difference between the two Bishnoi rows at 0.6 and 1.0 M, and less than half of it at 1.5 M. With the coefficient 10 % lower both property pairs fit equally well (rms "
    f"{f['c5_rms_BRmix_kg']:.1f} % with the solution properties, {f['c5_rms_BR_kg']:.1f} % with water). The table tests the constants as "
    "printed; the runs do not say which property set is right.")
print("Bishnoi row for a gas-film coefficient x 0.9:", np.round(f["_kg"][0.9], 1), " x 1.1:", np.round(f["_kg"][1.1], 1))

# %%
VARIANTS = (("rule of Derks et al.", {}, "used"), ("rule, P < 9 mbar", {}, 900.0), ("all runs", {}, "all"), ("D_PZ x 0.8", dict(dpz=0.8), "used"),
            ("D_PZ x 1.35", dict(dpz=1.35), "used"), ("k_L x 0.9", dict(kl=0.9), "used"), ("k_L x 1.1", dict(kl=1.1), "used"))
print(f"{'':<22}" + "".join(f"{NAMES[k]:>32}" for k in M.SETS) + "\n" + f"{'':<22}" + "".join(f"{'rms   range of 7       40 C':>32}" for _ in M.SETS))
VAR = {}
for lab, kw, runs in VARIANTS:
    VAR[lab] = {k: 100 * (v - 1) for k, v in M.flux_table(M.load_series(DATA["runs"], DATA["table"], Config(**kw)), runs=runs).items()}
# the gas film of Bishnoi and Rochelle moves their two rows only
KG = {w: M.kg_rows(SERIES, DATA["bishnoi"], 0.1, water=w) for w in (True, False)}
for factor in (0.9, 1.1):
    VAR[f"k_g x {factor} (BR sets)"] = VAR["rule of Derks et al."] | {"BRown": KG[True][factor], "BRk2_DKprops": KG[False][factor]}
for lab, v_ in VAR.items():
    print(f"{lab:<22}" + "".join(f"{M.rms_log(1 + v[:7] / 100):12.1f}{v[:7].min():+7.1f}..{v[:7].max():+5.1f}{v[7]:+6.1f}" for v in v_.values()))
low_mix = [v["BRk2_DKprops"][:7].max() for v in VAR.values()]
assert max(low_mix) < 0
say(f"The first mix (Bishnoi k2, solution properties) is low in all seven series under all {len(VAR)} variants, but with the gas-film coefficient "
    f"10 % lower by as little as {f['c5_mix_kg_short']:.1f} %, and its rms ({f['c5_rms_BRmix_kg']:.1f} %) is then close to that of the matched set "
    f"({f['c5_rms_BR_kg']:.1f} %). **The second mix is not separated so firmly by the series means:** with a piperazine diffusivity 20 % lower "
    f"its rms is {f['c5_rms_mix_dpz08']:.1f} %, against {f['c5_rms_BR_dpz08']:.1f} % for the matched Bishnoi set. Over all runs its series means even "
    f"have the lowest rms, {f['c5_all_DKmix']:.1f} %, but that is a cancellation: the set is {f['c5_DKmix_low']:.0f} to {f['c5_DKmix_high']:.0f} % "
    f"too high on the runs inside the rule and {f['c5_DKmix_out_low']:.0f} to {f['c5_DKmix_out_high']:.0f} % too low on those outside it. Run by run, "
    f"over the {f['c5_n_cold']} runs at 20 to 30 °C, it is the worst of the four, {f['c5_run_all_DKmix']:.1f} %, against {f['c5_run_all_BR']:.1f} % "
    f"(Bishnoi, water), {f['c5_run_all_BRmix']:.1f} % (Bishnoi, solution) and {f['c5_run_all_DK']:.1f} % (Derks, solution). Outside the rule, from "
    f"{f['c5_ceiling_Pmin']:.0f} mbar up, the flux depends on $k_L$, $D_{{PZ}}$ and $D$ and hardly on $k_2$: both sets with the water properties are "
    f"{min(f['c5_ceiling_water'], f['c5_ceiling_water_DK']):.0f} to {max(f['c5_ceiling_water'], f['c5_ceiling_water_DK']):.0f} % too low there, both "
    f"with those of the solution {min(f['c5_ceiling_solution'], f['c5_ceiling_solution_BR']):.0f} to "
    f"{max(f['c5_ceiling_solution'], f['c5_ceiling_solution_BR']):.0f} %. This is with the printed $k_L$ kept. In the penetration and surface-renewal "
    f"theories $k_L$ goes as $\\sqrt{{D}}$; scaled in that way, the sets with the water properties are {f['c5_ceiling_water_sqrtD']:.1f} % (Bishnoi) "
    f"and {f['c5_ceiling_water_DK_sqrtD']:.1f} % (Derks) too low there, and the difference between the property pairs nearly disappears.")

# %% [markdown]
# ### R3. 40 °C, with the reversible film
#
# On the runs that the rule keeps, both matched sets give too much flux at 40 °C. Derks et al. write that the exception at 313 K "is partly due to the effect of
# reversibility of the reaction on our experimental results at this temperature" (p. 6849), and that "it was decided to omit this data point
# from the Arrhenius fit" (p. 6850). Their approximate route raises the constant from 95.3 to 104.1 (Table 9). They conclude that
# reversibility "only has a marginal influence on the actual kinetics experiments", on the ground that the reversible and
# irreversible ceilings differ by no more than "10-20%", with 10 % as the largest effect on the constant (p. 6846). They add that the
# approximation brings an error into the constant, and cite Hogendoorn et al. (1997) for an average deviation from the exact numerical
# solution that is "always less than 5%" for their conditions.
#
# The film of this page gives the factor directly: for each run, the constant that reproduces the measured flux with the reversible
# reaction, over the one with the irreversible reaction. Both routes use the same runs, those with $E_{\infty,rev} > 1.2 E$.

# %%
R = B["reversibility"]
rv, s = R["_rev"], R["_warm"]
print("40 C, 1.0 M; factor on k2 from reversibility")
print("P, mbar           " + "".join(f"{p / 100:7.1f}" for p in s.P[rv["runs"]]))
for lab, k in (("reversible film", "film"), ("approximate route", "approximate"), ("one-line formula", "one_line")):
    print(f"{lab:<18}" + "".join(f"{x:7.3f}" for x in rv[k]))
pr = float(ratio[7, 1])
print(f"\nmean over the same {R['c7_n_runs']} runs: film {R['c7_film']:.3f}, approximate route {R['c7_approximate']:.3f}; printed ratio {pr:.3f} (104.1/95.3)")
print("excess flux at 40 C on the", int(s.used.sum()), "runs of the flux table, %: "
      f"irreversible film {R['_irr40']['BRown']:+.1f} (Bishnoi set) and {R['_irr40']['DKown']:+.1f} (Derks set); "
      f"reversible film {R['c7_BR_reversible']:+.1f} and {R['c7_DK_reversible']:+.1f}")
for factor in (0.5, 2.0):
    X = M.study_reversibility(DATA, Config(k_eq=factor))
    print(f"K x {factor}: factor in the film {X['c7_film']:.3f}, share of the excess removed {X['c7_share_low_pct']:.1f} to {X['c7_share_high_pct']:.1f} %")
print("the same factor, all series (one-line formula):", " ".join(
    f"{M.geometric_mean(M.one_line_factor(x, x.used & (x.margin_rev > 0))):.3f}" for x in SERIES.values()))

# %%
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
for a, P in zip(ax[:2], (640.0, 4210.0)):
    m = M.ReactiveFilm(491.0, s.c, s.interface(P), s.r, s.K, 400).solve()
    y, w = m.u[:, 0], m.u[:, 1]
    a.semilogx(m.x_c * 491, y, "C0", label="CO2, [CO2]/$c_i$")
    a.semilogx(m.x_c * 491, M.co2_equilibrium(0.5 * w, s.interface(P), s.K), "C3--", label="CO2 at equilibrium")
    a.semilogx(m.x_c * 491, 1 - w, "C2", label="free piperazine, [PZ]/c")
    a.set_xlim(1e-2, 491)
    a.set_xlabel("distance from the interface, x Ha")
    a.set_title(f"40 °C, 1.0 M, {P / 100:.1f} mbar, Ha = 491", fontsize=10)
ax[0].legend(fontsize=8)
ax[2].semilogx(s.P[rv["runs"]] / 100, rv["film"], "o", label="reversible film")
ax[2].semilogx(s.P[rv["runs"]] / 100, rv["approximate"], "s", fillstyle="none", label="approximate route (Eq. B.6)")
ax[2].axhline(pr, color="k", ls=":", label="printed, Table 9")
ax[2].set_xticks([5, 10, 20, 40], ["5", "10", "20", "40"])
ax[2].set_xticks([], minor=True)
ax[2].set_xlabel("CO2 pressure, mbar")
ax[2].set_ylabel("k2 with over without reversibility")
ax[2].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say(f"On the same {R['c7_n_runs']} runs reversibility raises the constant by {100 * (R['c7_film'] - 1):.1f} % in the film and by {100 * (R['c7_approximate'] - 1):.1f} % by the approximate "
    f"route (printed: {100 * (pr - 1):.1f} %). The film shows why its effect is small: at 6.4 mbar the equilibrium CO2 at the interface is {R['c7_interface_co2']:.2f} % of the dissolved CO2. "
    f"The effect grows with pressure, to a factor {R['c7_film_max']:.2f} for the highest run. The approximate route lowers the ceiling instead. At the same constant its $E$ lies "
    f"{-R['c7_route_error_high']:.1f} to {-R['c7_route_error_low']:.1f} % below the film on these runs. In $k_2$ that is {R['c7_route_k2_gap']:.1f} % on average, more than the effect it is meant to estimate. Derks et al. do not say whether their 5 % is "
    "meant for $E$ or for the constant; against the film of this page a deviation of less than 5 % holds for $E$, not for $k_2$. In the film their conclusion that the "
    "influence is marginal is supported, and more strongly than by their own estimate.")
say(f"With the reversible film the excess at 40 °C goes from {R['_irr40']['BRown']:.1f} to {R['c7_BR_reversible']:.1f} % for the Bishnoi set and from {R['_irr40']['DKown']:.1f} to {R['c7_DK_reversible']:.1f} % for the "
    f"Derks set: {R['c7_share_low_pct']:.0f} to {R['c7_share_high_pct']:.0f} % of it, counted in logarithms, with the printed equilibrium constant and one diffusivity for "
    f"all piperazine species. With half the equilibrium constant it is up to {R['c7_share_halfK_pct']:.0f} %. Products that diffuse more slowly than piperazine are "
    f"not computed here. The cause of the rest is not established. These excesses are those of the runs that the rule keeps, up to "
    f"{B['flux']['c6_Pmax']:.0f} mbar. From {B['flux']['c6_Pmin_out']:.0f} mbar up both sets are too low ({B['flux']['c6_out_BR_short']:.1f} % Bishnoi, "
    f"{B['flux']['c6_out_DK_short']:.1f} % Derks), so that the smaller excess over all runs ({B['flux']['c6_all_BR']:.1f} and "
    f"{B['flux']['c6_all_DK']:.1f} %) is a cancellation. Derks et al. treat the gas as pure CO2 (p. 6840) and print no gas-side coefficient, "
    f"so a gas-side resistance from the water vapour can be neither shown nor excluded. That the first mixed set is only {F['BRk2_DKprops'][7]:.1f} % high at 40 °C is no support for it: its shortfall at "
    "the lower temperatures and the excess at 40 °C cancel.")

# %% [markdown]
# ## Validation
#
# - **A second route for the film.** Integrating the piperazine balance by hand gives $z = (c_i/(rc))\,(E(1-x) - y)$ and leaves one equation for
#   $y$ with the unknown $E$, solved by collocation (`scipy.integrate.solve_bvp`). It shares the physical model and the starting
#   guess with the pymrm film, not the discretisation.
# - **Orders**, by two definitions: from successive differences (self-convergence) and against the collocation. The window 1.8 to 2.2 is applied
#   to both.
# - **Round-off.** The finest solve is repeated from another starting profile; the change is compared with the last grid difference.

# %%
print(f"{'case':<24}{'E, pymrm':>14}{'E, collocation':>16}   orders, successive      orders, against collocation")
for k, (a, b) in B["routes"]["_routes"].items():
    _, o1, o2 = B["orders"]["_orders"][k]
    print(f"{k:<24}{a:14.6f}{b:16.6f}   " + " ".join(f"{x:.3f}" for x in o1) + "            " + " ".join(f"{x:.3f}" for x in o2))
o = B["orders"]
print(f"largest relative gap below 1e-5 (here {B['routes']['c1_route_gap']:.1e})")
print(f"round-off over the last grid difference: below 1e-3 at the six points up to 42.1 mbar (here {o['c2_roundoff']:.1e}); "
      f"change of E from another starting profile, relative: below 1e-8 at all eight points (here {o['c2_start_change']:.1e})")

# %%
say(f"The planned window of 1e-3 for the ratio of round-off to grid difference was missed at 463 mbar (here {o['_roundoff_463mbar']:.1e}), "
    f"because the last grid difference there is only (here {o['_diff_463mbar']:.0e}) of $E$.")

# %% [markdown]
# ### Claims and break table
#
# All rules were set with the values of a planning calculation known, so a claim that passes is a check of the page, not a test passed
# blind. Two rules decide the message: a matched set must have an rms below 6 % and a mixed set above 8 % (CHOSEN).

# %%
D0 = {k: v for study in B.values() for k, v in study.items() if not k.startswith("_")}
CH = "chosen"
V = lambda r=1e-6: dict(rtol=r)   # noqa: E731
SPEC = [  # (name, kind, options)
    ("c1_route_gap", "bound", dict(max=1e-5, basis="tolerance", note="pymrm film against collocation, 8 points")),
    ("c1_E_irr", "value", V()),
    ("c1_E_rev", "value", V()),
    ("c2_order_min", "bound", dict(min=1.8, max=2.2, basis="theory", note="successive differences, 100 to 800 cells")),
    ("c2_order_max", "bound", dict(min=1.8, max=2.2, basis="theory", note="successive differences, 100 to 800 cells")),
    ("c2_ref_order_min", "bound", dict(min=1.8, max=2.2, basis="theory", note="against the collocation")),
    ("c2_ref_order_max", "bound", dict(min=1.8, max=2.2, basis="theory", note="against the collocation")),
    ("c2_roundoff", "bound", dict(max=1e-3, basis="tolerance", note="other start over last grid difference, 6 points up to 42.1 mbar")),
    ("c2_start_change", "bound", dict(max=1e-8, basis="tolerance", note="relative change of E from another start, 8 points")),
    ("c3_table6_dev", "bound", dict(max=1.0, basis=CH, note="%, k_ov of Derks Table 6, worst of 8")),
    ("c3_table7_dev", "bound", dict(max=1.0, basis=CH, note="%, E_inf of Derks Table 7, worst of 8")),
    ("c3_table9_gap", "bound", dict(max=0.015, basis=CH, note="k_ov ratio of Derks Table 9, worst of 8")),
    ("c3_table5_rms", "bound", dict(max=4.0, basis=CH, note="%, Bishnoi Table 5, rms of ln")),
    ("c4_max_dev", "bound", dict(max=10.0, basis=CH, note="%, Bishnoi set, worst series mean of 7")),
    ("c4_BR_high", "value", V()), ("c4_DK_low", "value", V()), ("c4_DK_high", "value", V()),
    ("c4_n_runs", "exact", dict(margin=B["flux"]["_n_margin"], min_margin=1e-3, note="of 158 runs with E_inf > 1.2 E")),
    ("c4_kg_shift", "value", V()), ("c4_kg_shift_06", "value", V()),
    ("c5_rms_BR", "bound", dict(max=6.0, basis=CH, note="%, matched")), ("c5_rms_DK", "bound", dict(max=6.0, basis=CH, note="%, matched")),
    ("c5_rms_BRmix", "bound", dict(min=8.0, basis=CH, note="%, mixed")), ("c5_rms_DKmix", "bound", dict(min=8.0, basis=CH, note="%, mixed")),
    ("c5_BRmix_short_low", "value", V()), ("c5_BRmix_short_high", "value", V()), ("c5_DKmix_low", "value", V()), ("c5_DKmix_high", "value", V()),
    ("c5_rms_BRmix_kg", "value", V()), ("c5_rms_mix_dpz08", "value", V()), ("c5_rms_BR_dpz08", "value", V()),
    ("c5_all_BR", "value", V()), ("c5_all_DK", "value", V()), ("c5_all_BRmix", "value", V()), ("c5_all_DKmix", "value", V()),
    ("c5_reuse_k2", "value", V()), ("c5_reuse_gap", "value", V()), ("c5_reuse_gap_high", "value", V()),
    ("c5_reuse_P5_mbar", "value", V()),
    ("c5_reuse_k2_06", "value", V()), ("c5_reuse_k2_10", "value", V()), ("c5_reuse_k2_15", "value", V()),
    ("c5_ceiling_water", "value", V()), ("c5_ceiling_water_DK", "value", V()), ("c5_ceiling_solution", "value", V()),
    ("c5_ceiling_solution_BR", "value", V()),
    ("c5_ceiling_n", "exact", dict(margin=B["flux"]["_n_margin"], min_margin=1e-3, note="runs at 20 to 30 C outside the rule")),
    ("c5_n_cold", "exact", dict(structural=True, note="rows of the data in the seven series")),
    ("c5_ceiling_Pmax", "value", V()), ("c5_ceiling_Pmin", "value", V()),
    ("c5_run_BR", "value", V()), ("c5_run_DK", "value", V()), ("c5_run_BRmix", "value", V()), ("c5_run_DKmix", "value", V()),
    ("c5_run_all_BR", "value", V()), ("c5_run_all_DK", "value", V()), ("c5_run_all_BRmix", "value", V()), ("c5_run_all_DKmix", "value", V()),
    ("c5_DKmix_out_low", "value", V()), ("c5_DKmix_out_high", "value", V()),
    ("c5_conv_in_max", "value", V()), ("c5_conv_out", "value", V()),
    ("c5_ceiling_water_sqrtD", "value", V()), ("c5_ceiling_water_DK_sqrtD", "value", V()),
    ("c6_Pmax", "value", V()), ("c6_Pmin_out", "value", V()), ("c6_conv", "value", V()),
    ("c6_out_BR_short", "value", V()), ("c6_out_DK_short", "value", V()), ("c6_all_BR", "value", V()), ("c6_all_DK", "value", V()),
    ("c5_mix_kg_short", "value", V()), ("c5_rms_BR_kg", "value", V()),
    ("c5_reuse_film_gap", "bound", dict(max=0.1, basis=CH, note="%, absorption_flux against the pymrm film, 0.8 M, 5 mbar")),
    ("c6_BR", "value", V()), ("c6_DK", "value", V()), ("c6_BRmix", "value", V()), ("c6_DKmix", "value", V()),
    ("c7_film", "bound", dict(max=1.05, basis=CH, note="film factor on k2, 40 C")),
    ("c7_approximate", "bound", dict(min=1.08, basis=CH, note="approximate route, same runs")),
    ("c7_n_runs", "exact", dict(margin=R["_n_margin"], min_margin=1e-2, note="runs with E_inf,rev > 1.2 E")),
    ("c7_film_max", "value", V(1e-5)), ("c7_interface_co2", "value", V(1e-5)),
    ("c7_route_error_low", "value", V(1e-5)), ("c7_route_error_high", "value", V(1e-5)),
    ("c7_route_k2_gap", "value", V(1e-5)),
    ("c7_one_line_gap", "bound", dict(max=2e-3, basis=CH, note="one-line factor against the film, worst run")),
    ("c7_BR_reversible", "value", V(1e-5)), ("c7_DK_reversible", "value", V(1e-5)),
    ("c7_share", "bound", dict(max=0.25, basis=CH, note="share of the 40 C excess (ln) that reversibility removes")),
    ("c7_share_low_pct", "value", V(1e-5)), ("c7_share_high_pct", "value", V(1e-5)), ("c7_share_halfK_pct", "value", V(1e-5)),
    ("c7_hatta_gap", "value", V(1e-5)),
    ("c7_hatta_n", "exact", dict(structural=True, note="three runs in each of eight series")),
]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)
for literal, name in (("9", "c4_max_dev"), ("10", "c5_BRmix_short_low"), ("36", "c5_ceiling_Pmax"), ("61", "c6_Pmax"), ("11", "c6_BR"),
                      ("14", "c6_DK")):
    claims.says(literal, name)          # the opening paragraph

# %%
ROWS = [  # (defect, configuration, studies rerun)
    ("pymrm film only: r = D_PZ/D instead of its square root", Config(r_power=1.0), ("routes", "reuse")),
    ("pymrm film only: exponent 0.6 instead of the square root", Config(r_power=0.6), ("hatta",)),
    ("uniform grid", Config(stretch=0.0), ("orders",)),
    ("film solves stopped at a step of 1e-2", Config(newton_tol=1e-2), ("orders",)),
    ("one mole of piperazine per mole of CO2 in Eq. 10", Config(nu=1.0), ("tables", "flux", "reuse")),
    ("N2O properties not converted to CO2", Config(n2o_analogy=False), ("tables", "flux")),
    ("Bishnoi's lines forced through the origin", Config(intercept=False), ("tables",)),
    ("property sets exchanged, constant not converted", Config(exchange=True), ("flux", "reuse")),
    ("40 C fluxes x 1.10", Config(flux40=1.10), ("flux",)),
    ("run rule E_inf > 1.5 E instead of the authors' 1.2 E", Config(rule=1.5), ("flux",)),
    ("D_PZ x 1.6", Config(dpz=1.6), ("flux",)),
    ("k_L of the water sets not scaled (exponent 0 instead of 0.5)", Config(kl_exp=0.0), ("flux",)),
    ("gas-film coefficient moved by 20 % instead of 10 %", Config(kg_move=0.2), ("flux",)),
    ("equilibrium constant x 0.3", Config(k_eq=0.3), ("routes", "reversibility")),
    ("equilibrium constant x 0.05", Config(k_eq=0.05), ("reversibility",)),
    ("equilibrium constant x 10", Config(k_eq=10.0), ("reversibility",)),
]
claims.define_rows([r for r, _, _ in ROWS])
print(f"{'injected defect':<58}{'failed':>7}  examples")
CAUGHT = set()
for row, cfg, studies in ROWS:
    hit = []
    for st in studies:
        X = M.STUDIES[st](DATA, cfg)
        for name, _, _ in SPEC:
            if name in X and claims.breaks(row, name, float(X[name])):
                hit.append(f"{name} {X[name]:.4g}")
                CAUGHT.add(name)
    print(f"{row:<58}{len(hit):7d}  " + "; ".join(hit[:3]))
print(f"{len(ROWS)} rows; {len(CAUGHT)} of {len(SPEC)} claims are failed by at least one row")
print(f"run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# With the loose tolerance the orders from successive differences stay at 2 while the orders against the collocation do not: the solves
# converge to a different number. The two definitions are therefore both kept.
#
# **What the page does not claim.** That either constant or either paper is in error, or that 70 or 53.7 is the constant of the reaction. That the
# runs show which CO2 properties are right. What causes the deviation at 40 °C. Anything on the rate constants of Sun et al. (2005).

# %% [markdown]
# ## What pymrm adds
#
# The reduction needs no pymrm: the flux table is algebra. The film model shows why reversibility is small and checks the one-line
# formula, which would do for these runs; the approximate route lowers the ceiling instead and overstates the effect. What the
# page adds to the two papers is the size of the property effect on the printed fluxes, also at 1.0 and 1.5 M where Bishnoi and Rochelle did not
# measure, and the film calculation at 40 °C.

# %% [markdown]
# ## Reuse

# %%
u, f = B["reuse"], B["flux"]
say(f"- **Below the ceiling, take a rate constant together with its $D$ and $m$.** `absorption_flux(k2, D, m, kL, D_pz, P, T, c)` returns the flux "
    f"into unloaded piperazine in kmol/(m² s), with $k_2$ in m³/(kmol s) and $P$ in Pa. In the runs of this page \"below the ceiling\" is "
    f"$E_\\infty > 1.2\\,E$, up to {f['c5_ceiling_Pmax']:.0f} mbar at 20 to 30 °C.\n"
    f"- **To use one set of properties at all pressures, convert the constant to the properties of the solution:** $k_2' = k_2\\,D m^2/(D' m'^2)$, "
    f"`convert_k2`. This keeps the pseudo-first-order flux, and the ceiling, which the constant does not affect, then gets the diffusivity of the "
    f"solution. On the runs of Derks et al. at 20 to 30 °C the constant of Bishnoi and Rochelle converted in this way is within "
    f"{f['c5_conv_in_max']:.0f} % in every series mean inside the rule and {f['c5_conv_out']:.0f} % too low outside it. With the water properties "
    f"and the same $k_L$ it is {f['c5_ceiling_water']:.1f} % too low there; with $k_L$ of the water set scaled as $\\sqrt{{D}}$ it is "
    f"{f['c5_ceiling_water_sqrtD']:.1f} % too low, close to the converted constant. At 40 °C the converted constant is {f['c6_conv']:.0f} % too high "
    f"inside the rule. The result belongs to the composition at which $D$ and $m$ are taken (25 °C: {u['c5_reuse_k2_06']:.0f} at 0.6 M, "
    f"{u['c5_reuse_k2_10']:.0f} at 1.0 M, {u['c5_reuse_k2_15']:.0f} at 1.5 M; {u['c5_reuse_k2']:.1f} at the 0.8 M used below, in m³/(mol s)) "
    f"and is no new measurement of the constant.")

# %% [markdown]
# Both, tried at a composition that neither paper measured, 0.8 M at 25 °C (solution properties interpolated between 0.6 and 1.0 M):

# %%
u = B["reuse"]
assert u["_n_roots"] == 1
T, c, D, m, Dw, mw, kL, D_pz, k2, k2n, own, own_film = u["_reuse"]
for P in (500.0, 2000.0, 46300.0):
    a, b = (1e6 * M.absorption_flux(k_, D_, m_, kL, D_pz, P, T, c) for k_, D_, m_ in ((k2, Dw, mw), (k2n, D, m)))
    print(f"P = {P / 100:5.0f} mbar: k2 = {k2 / 1e3:.1f} with water {a:.3f}, k2' = {k2n / 1e3:.1f} with the solution {b:.3f} mmol/(m2 s), {100 * (b / a - 1):+.1f} %")
say(f"The constant 53.7 becomes {u['c5_reuse_k2']:.1f} m³/(mol s) for the solution properties. At 5 mbar the two fluxes differ by {u['c5_reuse_gap']:.1f} %, at {u['c5_reuse_P5_mbar']:.0f} mbar by 5 %, and at 463 mbar by "
    f"{u['c5_reuse_gap_high']:.0f} %. At 5 mbar the pymrm film gives the flux of the converted constant within 0.1 % (here {u['c5_reuse_film_gap']:.4f} %). "
    f"On the runs of Derks et al. outside the rule, with the printed $k_L$, the measurements are closer to the flux of the converted constant than "
    f"to that of the original pair ({f['c5_conv_out']:.0f} against {f['c5_ceiling_water']:.1f} % low).")

# %%
say(f"- **Reversibility:** `one_line_hatta(E, c, ci, r, K)` gives the Hatta number from a measured enhancement factor with the 2:1 equilibrium. At "
    f"{B['hatta']['c7_hatta_n']} runs in the eight series that the rule keeps, with and without the equilibrium, it differs from the film's Hatta number by at most "
    f"{B['hatta']['c7_hatta_gap']:.2f} %. Use it only there ($E_\\infty > 1.2\\,E$, with the reversible ceiling): closer to the ceiling it gives too high a value. For a loaded solution the bulk terms have to be added first.")

# %% [markdown]
# - **Related pages:** `F3.1`, `F3.2` and `F3.3` test the enhancement-factor formulas themselves (`F3.3` that of DeCoursey against the surface renewal
#   model), `F3.5` is CO2 in amine-promoted carbonate, `F3.6` a wetted-wall column section, `A3.2` the penetration theory.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

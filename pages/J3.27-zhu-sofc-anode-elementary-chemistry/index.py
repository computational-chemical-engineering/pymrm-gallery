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
# title: "Zhu et al. (2005): what the reforming kinetics are worth in a solid-oxide fuel cell anode"
# description: "A solid-oxide fuel cell anode with 42 elementary surface steps on nickel, dusty-gas transport and a 5 cm fuel channel, rebuilt from the paper. Elementary kinetics and equilibrated reforming give nearly the same total current there (800 °C, 0.5 V, 30 cm/s) because the fuel is almost used up; over the first half of the channel equilibrium delivers a tenth more."
# categories: [sec:J, struct:S2, struct:S3, struct:S9, struct:S10, tier:T1, data:tier4]
# date: 2026-12-22
# ---
#
# # Zhu et al. (2005): what the reforming kinetics are worth in a solid-oxide fuel cell anode
#
# **Catalog ID:** `J3.27` · **Structures:** `S2`, `S3`, `S9`, `S10` · **Tier:** T1
#
# A solid-oxide fuel cell can run on reformed natural gas and reform the rest of the methane inside its own porous
# nickel anode. Zhu, Kee, Janardhanan, Deutschmann and Goodwin (2005) model such a cell with 42 elementary surface
# reactions, dusty-gas transport and a 5 cm fuel channel, and compare it with a limit in which reforming and
# water-gas shift are so fast that the gas is in chemical equilibrium everywhere in the anode ("equilibrium" below).
#
# **In the solid-oxide fuel cell of Zhu et al. (2005), which turns methane into hydrogen inside its nickel anode, the
# total current would hardly change if that reaction were infinitely fast, because the fuel is almost used up (feed
# 66 % H₂, 22 % CO, 12 % CH₄ at 30 cm/s; 800 °C, 0.5 V, 5 cm channel).** Their printed efficiency of 39.2 % means that 95 % to 96 % of the
# charge the fuel can give has become current, so at the same feed and voltage a faster reaction can add at most 5.4
# %. The authors themselves find the cell performance integrated over the entire channel "quite similar" for 42
# elementary reaction steps on the nickel and for a gas that is at chemical equilibrium everywhere in the anode, with
# more current upstream and less downstream at equilibrium. This page adds the size of the difference: the ratio of the
# currents summed from the inlet is largest at 2.4 cm, where equilibrium has delivered 1.10 times the current of the 42 steps, on the curves
# of the paper's Fig. 8 and in this page's model (1.07 with twice the printed nickel area, 1.16 with half of it).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.31.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.27-zhu-sofc-anode-elementary-chemistry"  # equals the page directory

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
# Imports. pymrm: construct_grad, construct_div, BlockLayout and newton (the anode, in model.py),
# checks.check_jacobian, checks.observed_orders and checks.find_roots. numpy and scipy: the surface mechanism, the
# dusty-gas inversion, the channel march and the reference routes.
import contextlib
import io
import re
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}


def say(text, **v):
    """Prose whose numbers, written as ``<<name:format>>``, come from the computation."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# The cell is anode-supported: a porous nickel and zirconia layer 1220 µm thick carries a 25 µm electrolyte. Fuel
# diffuses from the channel through the anode to the electrolyte, where hydrogen reacts with oxygen ions to steam and
# gives up two electrons. The steam diffuses back, and on its way it meets methane and carbon monoxide on the nickel
# surface and turns them into more hydrogen.
#
# The authors ask how much the surface kinetics matter. They compare Table I (42 elementary steps) with a case in
# which very high rates are imposed on two global reactions, so that the gas in the anode is at equilibrium
# (Eqs. 52-53), and conclude: "In spite of the local differences, the cell performance integrated over the entire
# channel is quite similar for the two cases" (p. A2437). They also write that at the exit the current density is low
# "because the fuel has been mostly consumed" (p. A2436). The page puts the two statements together. When nearly
# all fuel is converted, every model that converts it gives nearly the same total current. The value of the kinetics must
# be looked for before the fuel runs out.
#
# There are no measurements for this reforming cell. Figs. 5, 6 and 8 are model curves. The cell data in the paper
# (Fig. 4, upper panel) are those of Jiang and Virkar (J. Electrochem. Soc. 150, A942, 2003; cited by the paper, not
# read for this page). They are for mixtures of hydrogen and steam, and the authors fitted their electrochemical
# constants to them. The paper reports validation of the mechanism in
# monoliths and in porous Ni-YSZ anode structures (p. A2433), not in a working cell.

# %% [markdown]
# ## The published model
#
# **Channel** (Eqs. 4-6, p. A2428): isothermal, isobaric plug flow. Every species leaves or enters through the anode
# face, $\mathrm{d}F_k/\mathrm{d}x = -P_e N_k(y=0)$, with $P_e$ the active width; the page counts fluxes positive from
# the channel into the anode ($y$ from the channel to the electrolyte).
#
# **Anode** (Eqs. 8-10, p. A2429): $\mathrm{d}N_k/\mathrm{d}y = A_s \dot s_k$, with all surface species steady,
# $\dot s_\mathrm{surf} = 0$, and site balance $\sum\theta = 1$. The rates are mass-action products of Table I with
# $k = A T^n \exp(-E/RT)\exp(-\epsilon\theta_{CO}/RT)$ (Eq. 30, p. A2433).
#
# **Dusty gas** (Eqs. 11-17, pp. A2429-A2431):
#
# $$\sum_{l\ne k}\frac{c_l N_k - c_k N_l}{c_t D^e_{kl}} + \frac{N_k}{D^e_{k,Kn}}
#   = -\nabla c_k - \frac{c_k}{D^e_{k,Kn}}\frac{B_g}{\mu}\nabla p$$
#
# with $D^e_{kl} = (\phi/\tau) D_{kl}$, $D^e_{k,Kn} = \tfrac43 (\phi/\tau) r_p\sqrt{8RT/\pi W_k}$ and
# $B_g = \phi^3 d_p^2/(72\tau(1-\phi)^2)$.
#
# **Electrolyte face** (Eq. 18): $N_{H_2} = i/2F$, $N_{H_2O} = -i/2F$, all other fluxes zero.
#
# **Voltage** (Eqs. 24, 26-27, 37-38, 45-49):
# $E_\mathrm{cell} = E_\mathrm{rev} - \eta_a - iR_{el} - \eta_c - \eta_\mathrm{max}(1 - i/i_\mathrm{max})$. The reversible
# potential takes the hydrogen and steam pressures at the electrolyte. Anode: $i = i_0[e^{3F\eta/2RT} -
# e^{-F\eta/2RT}]$, with $i_0 = i^*_{H_2}(p_{H_2}/p^*)^{1/4}p_{H_2O}^{3/4}/(1+(p_{H_2}/p^*)^{1/2})$. Cathode:
# $i = 2i_0\sinh(F\eta/2RT)$.
#
# **Efficiency** (Eq. 51): electrical work over the heat of full oxidation of the feed.
#
# | symbol | code | symbol | code |
# |---|---|---|---|
# | $c_k/c_t$ (pressure in atm) | `u`, unknowns `c`, `e` | $\theta$ | `SurfaceMechanism.theta` |
# | $N_k/c_t$ | `flux`, `n0` at the channel | $\dot s_k$ | `rate` |
# | $A_s/c_t$ | `Cell.source` | $H$ of Eq. 17 | `Cell.h_matrix` |
# | $B_g p/\mu$ at 1 atm | `Cell.kappa` | charge $\int_0^x i\,\mathrm{d}x$ | `charge(x)` |

# %% [markdown]
# ## Parameters and assumptions
#
# Printed, and used as printed apart from the sticking factor and the O₂ steps below: Table I (p. A2430), Table II (p.
# A2435), the electrochemical constants of p. A2434, the channel of pp. A2435-A2436 (5 cm, 1 mm², $P_e$ = 1.2 mm; 66 %
# H₂, 22 % CO, 12 % CH₄ at 30 cm/s, 800 °C, 1 atm). They are listed in `model.py`.
#
# Four of these constants were fitted by the authors to measured cell performance: the two exchange constants $i^*_{H_2}$
# and $i^*_{O_2}$ (adjusted to the button-cell data of Jiang and Virkar, pp. A2434 and A2436) and the leakage constants
# $\eta_\mathrm{max}$ and $i_\mathrm{max}$ (determined empirically, p. A2435).
#
# **CHOSEN by the page, because the paper does not print them:**
#
# - binary diffusivities by the Fuller correlation with the volumes of page `A4.5`, taken at the local pressure
#   ($D_{kl} \propto 1/p$), not scaled. The paper refers to "standard expressions derived from kinetic theory"
#   (p. A2429), which have this dependence;
# - gas viscosity 4e-4 g/(cm s); oxygen at 0.21 atm, uniform;
# - standard potential, equilibrium constants and heats of oxidation from the NIST rows of page `D3.8`, at 800 °C;
# - sticking coefficients $\gamma$ of Table I used as $\gamma/(1-\gamma/2)$, the usual correction for a surface that
#   removes a sizeable part of the molecules that hit it. The paper does not mention this factor. The drawn H₂,
#   H₂O, CO₂ and CO curves of Fig. 8 follow it (R3), and both readings are run;
# - the leakage term of Eq. 49 acts in the channel (the curves of Fig. 6 follow it);
# - equilibrium by the two laws of Eqs. 52-53 with NIST constants; where the page imposes it by fast rates, the rate
#   constant is 0.1 mol/(cm² s atm²);
# - the O₂ steps 3 and 4 are left out: there is no O₂ in the anode.
#
# One test gas for the numerical checks (CHOSEN): 33 % H₂, 9 % CH₄, 35 % H₂O, 11 % CO₂, 12 % CO at 0.5 V.
#
# The acceptance windows below were set before the page was run, but after planning runs of the same model had shown
# the values. They separate the readings tested here; they are not blind predictions. Two readings, the sticking factor
# and the leakage in the channel, were chosen because the drawn H₂, H₂O, CO₂, CO and potential curves follow them.
#
# The refit with free diffusivities was added after the first run. Its two windows (methane off by more than 0.02, end
# points of Fig. 4 below 0.7 of the drawn ones) were set with the value known, and so was the bound 1e-5 on the
# Jacobian mismatch, which measures the error of the central differences.
#
# **Assumptions of the paper kept here:** only H₂ gives charge; uniform temperature and pressure in the channel; no
# coke and no nickel oxide. The paper chooses conditions where coking is not a primary concern (p. A2433); the page
# has no carbon phase and draws no conclusion about coking (the check table gives the feed a graphite activity above 1).

# %%
print("cell (Table II):", M.TABLE_II)
print("electrochemistry (p. A2434):", M.ELECTRO)
print("channel:", M.CHANNEL, "feed H2, CH4, H2O, CO2, CO:", M.FEED)
print(f"CHOSEN: viscosity {M.MU} g/(cm s), O2 {M.P_O2} atm")

# %% [markdown]
# ## The data
#
# Three DIGITISED sets are model curves of the paper: the current of Fig. 8 (kinetic and equilibrium), the kinetic
# mole fractions of Fig. 8, and the pressure rise and two reversible potentials of Fig. 6. A fourth holds points of Fig. 4:
# markers measured by Jiang and Virkar (2003) as the paper reproduces them, and the computed curve for 50 % H₂. `check_values.csv` holds
# 125 values computed from the same equations by a separate program that shares no code with this page.
#
# Borrowed rows, and what their pages found about them:
#
# - `A4.5`, Fuller diffusion volumes (H₂, H₂O, CO, CO₂, and C and H for methane). The page found that the volumes were
#   fitted to the same measurements their accuracy is quoted against, and that a free refit moves the simple-molecule
#   volumes by up to 1.8 %. None of the rows used here is flagged as resting on few points. The page tests a range of
#   ±15 % in the diffusivities, which is much wider.
# - `D3.8`, NIST Shomate rows. The ranges meet with small enthalpy steps; the one at 1000 K is 0.18 J/mol for H₂ and
#   does not matter here. All six species are inside their ranges at 800 °C. From the same page, two JANAF rows for
#   methane give the graphite activity of the feed in the check table.

# %%
D38 = "D3.8-degroote-froment-cpox-adiabatic-reformer"
thermo = M.Thermo(load_data("nist-webbook-shomate.csv", page=D38))
volumes = load_data("fuller-1966-table1-diffusion-volumes.csv",
                    page="A4.5-fuller-schettler-giddings").set_index("entry").diffusion_volume.to_dict()
janaf = load_data("nist-janaf-tables.csv", page=D38)
janaf = janaf[janaf.species == "CH4"].set_index("T_K").dfG
DFG_CH4 = 1e3 * (janaf[1000] + (janaf[1100] - janaf[1000]) * (M.T0 - 1000) / 100)


def make_cell(**kw):
    """The cell of Table II with the borrowed data."""
    return M.Cell(thermo, volumes, **kw)


cell = make_cell()
stream = M.FuelStream(cell)
LN_K = thermo.ln_k()
DATA = {"cell": cell, "current": load_data("zhu2005-fig8-current.csv", page=PAGE),
        "species": load_data("zhu2005-fig8-species-kinetic.csv", page=PAGE),
        "fig6": load_data("zhu2005-fig6.csv", page=PAGE)}
FIG4 = load_data("zhu2005-fig4.csv", page=PAGE)
for name in ("zhu2005-fig8-current.csv", "zhu2005-fig8-species-kinetic.csv", "zhu2005-fig6.csv", "zhu2005-fig4.csv"):
    print(cite_data(load_meta(name, page=PAGE)).replace(" \u2014 ", ", "))

# %% [markdown]
# ## PyMRM implementation
#
# `model.AnodeFV` solves the anode in one Newton system. The unknowns are the gas in $n$ cells, `(n, 5)`, the gas at
# the electrolyte face (5) and the current density (1), arranged by `BlockLayout`.
#
# - `construct_grad` with a prescribed value at both faces, `{"a": 0, "b": 1, "d": 1}` (that is $1\cdot c = d$, no
#   normal derivative, so the outward-normal sign does not enter). The channel gas and the electrolyte-face gas are
#   external vectors (`shapes_d`), so the operators are assembled once and reused along the whole channel.
# - The five fluxes at a face depend on all five pressures and gradients there (dusty gas, a 5 × 5 inversion);
#   `construct_div` with `nu=0` (plane layer) balances them against $A_s\dot s$.
# - The electrolyte-face gas has its own five equations (Eq. 18), and the current follows from the cell voltage.
# - The 13 coverages are local unknowns: every cell solves its own steady surface balance, started from the last
#   solution. Their derivatives with respect to the gas follow from the implicit function theorem, so the Jacobian
#   given to `newton` is exact.
#
# `scipy.integrate.solve_ivp` marches the channel, with an anode solve at every station (relative tolerance 1e-6).
#
# Two other routes check this one. A Chebyshev collocation of the same equations gives the kinetic anode with another
# discretisation. The limits (equilibrium, shift equilibrium with frozen methane, no reaction) need no boundary-value
# solve: without net surface production of an element its flux is constant, so $c(y)$ follows from an initial-value
# problem, and the channel gas depends on the charge passed only. The routes share the constitutive laws and the
# mechanism of `model.py`; the check table shares no code, but the same equations and chosen inputs.

# %%
_t = time.time()
ref = M.reference_runs(cell, stream)
CHECK = M.check_table(cell, stream, ref, make_cell, DFG_CH4)
with contextlib.redirect_stdout(io.StringIO()):            # raises when a row misses its tolerance
    deviations = assert_check_values(CHECK, page=PAGE)
print(f"check values: all {len(deviations)} agree within their tolerances; largest relative deviation below 1e-6 "
      f"(here {max(map(abs, deviations.values())):.1e})")
print("transcription guards (same closed forms in both programs): p*_H2, coverages of Eq. 40, electrolyte resistance, "
      "cathode constants, open-circuit voltages, ln K, HCO loop, efficiency caps, Q/K")
print("found by two different numerical methods: currents, pressure rises, utilisations, efficiencies and ratios")
TIMES["reference routes and check table"] = time.time() - _t

# %%
anode = M.AnodeFV(cell, M.SurfaceMechanism(), 40)
at_test = anode.solve(M.TEST_GAS, 0.5)
jac = check_jacobian(lambda z: anode.residual(z, M.TEST_GAS, e_cell=0.5), anode.z * 1.01)
print(f"test gas, n = 40: i = {at_test['i']:.6f} A/cm2, pressure rise {at_test['dp']:.4f} kPa")
print(f"Jacobian against central differences: largest relative mismatch below 1e-5 (here {jac['max_rel_error']:.1e})")

# %% [markdown]
# ## Results
#
# ### R1: Table I and the printed numbers of Eq. 41

# %%
B = {}                                                    # every number the page registers
printed41 = [("p* at 700 C", M.p_star_h2(973.15), 0.7, 1), ("p* at 900 C", M.p_star_h2(1173.15), 4.9, 1),
             ("coverage at 700 C", M.hydrogen_coverage(1.0, 973.15), 0.54, 2),
             ("coverage at 900 C", M.hydrogen_coverage(1.0, 1173.15), 0.31, 2)]


def eq41_matches(molar_mass=M.MOLAR_MASS["H2"]):
    """How many of the four printed numbers Eq. 41 gives after rounding, and the smallest distance to an edge."""
    values = [M.p_star_h2(973.15, molar_mass), M.p_star_h2(1173.15, molar_mass),
              M.hydrogen_coverage(1.0, 973.15, molar_mass), M.hydrogen_coverage(1.0, 1173.15, molar_mass)]
    half = [0.5 * 10.0**-d for *_, d in printed41]
    room = [h - abs(v - p) for v, (_, _, p, _), h in zip(values, printed41, half)]
    return sum(r > 0 for r in room), min(abs(r) / h for r, h in zip(room, half))


B["c1_match"], B["c1_margin"] = eq41_matches()
for name, value, printed, _ in printed41:
    print(f"{name:<20} computed {value:.4f}   printed {printed}")

loops = M.loop_closures()
B["c2_closed"] = max(abs(v) for k, v in loops.items() if k != "HCO")
B["c2_hco"] = loops["HCO"]
print("\nln of the product of K around each loop of Table I at 800 C (0 when consistent):")
for k, v in loops.items():
    print(f"  {k:<22} {v:+.5f}")


def table_mismatch(scale=None):
    """ln(K implied by Table I / K of NIST) for reforming, shift and hydrogen oxidation, with the sticking factor."""
    return M.table_equilibrium(scale=scale) - LN_K


gap_k = table_mismatch()
for k, v in zip(("smr", "wgs", "h2o"), gap_k):
    B[f"c3_{k}"], B[f"k_{k}"] = abs(v), np.exp(v)
k_plain = np.exp(M.table_equilibrium(sticking="printed") - LN_K)
say("Eq. 41 gives <<n>> of the 4 printed numbers. The closest call is p* at 900 °C, <<p:.4f>> atm, which rounds to the "
    "printed 4.9 with <<r:.3f>> atm to spare.\n\n"
    "Five of the six internal loops of Table I close within <<c:.1e>>. The sixth, through HCO (steps 25/26, 33/34, "
    "19/20 and 23/24), gives <<h:.3f>>.\n\n"
    "The forward and reverse constants also imply equilibrium constants. The paper says that the reverse constants are "
    "computed for thermodynamic consistency (p. A2433). Relative to NIST at 800 °C they are "
    "<<a:.2f>> for reforming, <<b:.2f>> for shift and <<d:.2f>> for hydrogen oxidation with the sticking factor, and "
    "<<ap:.2f>>, <<bp:.2f>> and <<dp:.2f>> with the coefficients as printed. The kinetic case therefore relaxes to a "
    "slightly different equilibrium than the equilibrium case; R4 shows what this changes.",
    n=B["c1_match"], p=printed41[1][1], r=4.95 - printed41[1][1], c=B["c2_closed"], h=B["c2_hco"], a=B["k_smr"], b=B["k_wgs"], d=B["k_h2o"],
    ap=k_plain[0], bp=k_plain[1], dp=k_plain[2])

# %% [markdown]
# ### R2: the cell on hydrogen and steam (Fig. 4)
#
# Fig. 4 is the only comparison with cell data in the paper. The measurements (upper panel) are those of Jiang and Virkar
# (2003), and for the paper they are a calibration and not a test: the two exchange constants and the leakage constants were
# adjusted to measured cell performance (pp. A2434-A2436). The gas contains no carbon, and hydrogen and steam alone have
# no net reaction on the surface, so the figure cannot say anything about Table I. Below, the page compares its model
# with the computed curves (lower panel), which checks its transport and electrochemistry, and then the two panels with
# each other.

# %%
def button_cell(x_h2, e_cell, chemistry, d_scale=1.0):
    """Current density of the cell on a hydrogen-steam mixture, finite volumes with n = 40."""
    return M.AnodeFV(make_cell(d_scale=d_scale), chemistry, 40).solve(np.array([x_h2, 0, 1 - x_h2, 0, 0]), e_cell)["i"]


# Where the curves of Fig. 4 end, read from the figure by eye to about 0.05 A/cm2: (H2 fraction, V) -> A/cm2
DRAWN_ENDS = {(0.25, 0.22): 2.58, (0.50, 0.03): 4.95, (0.75, 0.0): 6.8, (0.98, 0.02): 7.7}      # computed, lower panel


def measured(point):
    """Markers of the upper panel (Jiang and Virkar): name -> (H2 fraction for the model, V, A/cm2).

    The curve for 100 % H2 is run with 98 % H2, as in the computed panel: the anode law needs some steam.
    """
    d = FIG4[(FIG4.panel == "measured") & (FIG4.point == point)]
    return {f"m{min(p, 98)}": (min(p, 98) / 100, v, i) for p, v, i in zip(d.h2_pct, d.voltage_V, d.i_A_cm2)}


MEASURED_ENDS, MEASURED_HALF = measured("end"), measured("halfway")
DILUTED = [k for k in MEASURED_ENDS if k != "m98"]


def end_points(d_scale=1.0):
    """The model at the ends of the four computed and the six measured curves."""
    at = {**dict(zip(("r2_i25", "r2_i50", "r2_i75", "r2_i98"), DRAWN_ENDS)),
          **{f"r2_{k}": p[:2] for k, p in MEASURED_ENDS.items()}}
    out = {k: button_cell(*p, M.NoReaction(), d_scale) for k, p in at.items()}
    out["r2_end_low"] = min(out[f"r2_{k}"] - MEASURED_ENDS[k][2] for k in DILUTED)
    return out


def panel_ratio(computed=None):
    """Computed over measured current at 50 % H2, both panels of Fig. 4, at the measured voltages below 0.5 V."""
    d = FIG4[(FIG4.h2_pct == 50) & (FIG4.voltage_V < 0.5)]
    m, c = (d[d.panel == p].set_index("voltage_V").i_A_cm2.sort_index() for p in ("measured", "computed"))
    r = (c if computed is None else np.array([computed(v) for v in m.index])) / m
    return dict(f4_low=r.min(), f4_high=r.max()), m, c


B.update(end_points())
ratio4, meas50, comp50 = panel_ratio()
B.update(ratio4)
B["r2_blind"] = abs(button_cell(0.25, 0.22, M.SurfaceMechanism()) / B["r2_i25"] - 1)
drawn4 = list(DRAWN_ENDS.values())
say("At the voltages where the four computed curves of Fig. 4 end, the model gives <<a:.2f>> A/cm² (25 % H₂, 0.22 V), "
    "<<b:.2f>> (50 %, 0.03 V), <<c:.2f>> (75 %, 0 V) and <<d:.2f>> (98 %, 0.02 V). The curves are drawn to about "
    "<<e>>, <<f>>, <<g>> and <<h>> A/cm² (read by eye, about 0.05); the largest difference is <<m:.2f>>. The Fuller "
    "diffusivities are not scaled.\n\nWith and without the 42 steps the current is the same, to below 1e-8 (here "
    "<<n:.0e>>): an identity for a gas without carbon.", a=B["r2_i25"], b=B["r2_i50"], c=B["r2_i75"], d=B["r2_i98"],
    e=drawn4[0], f=drawn4[1], g=drawn4[2], h=drawn4[3], n=B["r2_blind"],
    m=max(abs(B[k] - v) for k, v in zip(("r2_i25", "r2_i50", "r2_i75", "r2_i98"), drawn4)))
say("**Computed against measured at the same gas.** The panels share one mixture, 50 % H₂. There the paper's computed current "
    "is <<lo:.1f>> to <<hi:.1f>> times the measured one between <<v1:.2f>> and <<v0:.2f>> V: <<c1:.2f>> against <<m1:.2f>> "
    "A/cm² at <<v1:.2f>> V and <<c0:.2f>> against <<m0:.2f>> at <<v0:.2f>> V (read from the figure, about 0.03). The other "
    "mixtures differ between the panels. The paper writes that \"the fit is not perfect\" and calls the agreement \"very "
    "reasonable\" (p. A2436).", lo=B["f4_low"], hi=B["f4_high"], v0=meas50.index[0], v1=meas50.index[-1],
    c0=comp50.iloc[0], c1=comp50.iloc[-1], m0=meas50.iloc[0], m1=meas50.iloc[-1])

# %% [markdown]
# ### R3: the 5 cm channel against the printed numbers and Figs. 6 and 8

# %%
_t = time.time()
eq = ref["equilibrium"]
base = M.channel_case(make_cell, DATA, n=40, limit=eq)
kin, prof = base["run"], base["prof"]
TIMES["baseline channel"] = time.time() - _t

_t = time.time()
READINGS = [                                              # (label, arguments); the first eleven vary what is not printed
    ("sticking as printed", dict(sticking="printed")),
    ("diffusivities x 0.85", dict(d_scale=0.85)), ("diffusivities x 1.15", dict(d_scale=1.15)),
    ("no leakage in the channel", dict(leakage=False)),
    ("viscosity x 0.5", dict(mu_scale=0.5)), ("viscosity x 2", dict(mu_scale=2.0)),
    ("i*_H2 x 0.5", dict(i_h2_scale=0.5)), ("i*_H2 x 2", dict(i_h2_scale=2.0)),
    ("i*_O2 x 0.5", dict(i_o2_scale=0.5)), ("i*_O2 x 2", dict(i_o2_scale=2.0)),
    ("catalyst area x 0.5", dict(area_scale=0.5)), ("catalyst area x 2", dict(area_scale=2.0)),
]
CASES = {"baseline, n = 20": M.channel_case(make_cell, DATA, limit=eq)}
for label, kw in READINGS:
    same_limit = set(kw) <= {"sticking", "area_scale"}     # the equilibrium case does not depend on these
    CASES[label] = M.channel_case(make_cell, DATA, limit=eq if same_limit else None, **kw)
TIMES["readings"] = time.time() - _t


def table_row(label, c):
    """One line of the readings table."""
    s = " ".join(f"{c[k]:7.4f}" for k in ("i", "e_channel", "e_wall", "dp") + M.SPECIES)
    return f"{label:<27}{c['eff']:7.2f} {s} {c['peak']:7.3f} {c['exit']:6.3f}"


print("root-mean-square distance from the drawn curves (Fig. 8 kinetic: i in A/cm2, mole fractions; Fig. 6: "
      "potentials in V, pressure rise in kPa)")
print(f"{'':<27}{'eff %':>7} {'i':>7} {'E chan':>7} {'E wall':>7} {'dp':>7} " + " ".join(f"{s:>7}" for s in M.SPECIES)
      + f" {'max':>7} {'exit':>6}")
print(table_row("baseline, n = 40", base))
for label, c in CASES.items():
    print(table_row(label, c))
print("max, exit: largest and final ratio of the charge delivered, equilibrium over kinetic (R4)")
B.update(c5_eff=base["eff"], c6_e_wall=base["e_wall"], c6_dp=base["dp"], c7_species=base["species"],
         c7_plain_co=CASES["sticking as printed"]["CO"], r3_i_rms=base["i"])
C5_SET = ("sticking as printed", "diffusivities x 0.85", "diffusivities x 1.15", "no leakage in the channel")
effs = [base["eff"]] + [CASES[k]["eff"] for k in C5_SET]
B["c5_low"], B["c5_high"] = min(effs), max(effs)
B["c5_25c"] = 100 * stream.charge * 0.5 / stream.heat_25c * base["util"]
B["r3_i_exit"], B["r3_dp_in"], B["r3_dp_out"] = prof["i"][-1], prof["dp"][0], prof["dp"][-1]

# %%
feed_60_40 = M.equilibrate(M.ELEMENTS @ [0, 0.6, 0.4, 0, 0], LN_K)[0]


def feed_gap(ch4):
    """Largest distance of the printed inlet H2, CH4 and CO from the equilibrium of CH4 + steam."""
    x = M.equilibrate(M.ELEMENTS @ [0, ch4, 1 - ch4, 0, 0], LN_K)[0]
    return max(abs(x[k] - M.FEED[k]) for k in (0, 1, 4))


B["c4_gap"] = feed_gap(0.6)
say("**With no number fitted by the page (two readings were chosen by the drawn curves) the channel gives an efficiency of "
    "<<e:.2f>> %; the paper prints 39.2 %.** With the heats "
    "of oxidation at 25 °C instead of 800 °C it is <<e25:.2f>> %, just outside the window of 0.5 points set for this "
    "comparison. Changing one reading at a time (sticking, diffusivities ±15 %, leakage) gives <<lo:.2f>> to <<hi:.2f>> "
    "%. The test is weak: all fuel used would give <<cap:.1f>> %. The exit current is <<ix:.2f>> A/cm² (printed: about "
    "0.2), and the pressure rise falls from <<p0:.1f>> to <<p5:.1f>> kPa (printed: around 12,000 Pa near the entrance "
    "and around 1000 Pa near the exit).\n\n"
    "The inlet gas is indeed close to the equilibrium of 60 % CH₄ and 40 % H₂O, as the paper says (p. A2436): H₂ "
    "<<h:.3f>>, CH₄ <<m:.3f>>, CO <<c:.3f>> against 0.66, 0.12, 0.22.\n\n"
    "The drawn curves tell the sticking readings apart. With the factor $1/(1-\\gamma/2)$ all five species of Fig. 8 lie "
    "within <<s:.4f>> (rms; reading error 0.003); with the coefficients as printed CO is off by <<co:.4f>>. "
    "A tenfold slower CO₂ pair (steps 9 and 10) misses CO by far more (break table). The leakage term is visible in "
    "Fig. 6: without it the potential at the electrolyte is off by <<l:.3f>> V instead of <<l0:.4f>> V. These "
    "statements compare the listed readings only; other changes of the constants could follow the curves as well.\n\n"
    "The current of Fig. 8 is followed to <<ir:.3f>> A/cm² (reading error 0.02), better with the coefficients as "
    "printed (<<ip:.3f>>): the figure does not favour one reading on every curve.",
    e=B["c5_eff"], e25=B["c5_25c"], cap=100 * stream.charge * 0.5 / stream.heat, lo=B["c5_low"],
    hi=B["c5_high"], ix=B["r3_i_exit"], p0=B["r3_dp_in"], p5=B["r3_dp_out"],
    h=feed_60_40[0], m=feed_60_40[1], c=feed_60_40[4], s=B["c7_species"], co=B["c7_plain_co"],
    l=CASES["no leakage in the channel"]["e_wall"], l0=B["c6_e_wall"], ir=B["r3_i_rms"],
    ip=CASES["sticking as printed"]["i"])

# %%
xs = np.linspace(0, 5, 201)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
cur, spc, f6 = DATA["current"], DATA["species"], DATA["fig6"]
for curve, colour, model_i in (("kinetic", "C0", M.CubicSpline(prof["x"], prof["i"])(xs)),
                               ("equilibrium", "C3", eq.i_of_x(xs))):
    d = cur[cur.curve == curve]
    ax[0].plot(d.x_cm[::3], d.i_A_cm2[::3], "o", ms=3.5, mfc="none", color=colour)
    ax[0].plot(xs, model_i, color=colour, label=curve)
ax[0].set(xlabel="x (cm)", ylabel="current density (A/cm²)", title="Fig. 8: current")
for k, s in enumerate(M.SPECIES):
    d = spc[spc.species == s]
    ax[1].plot(d.x_cm, d.mole_fraction, "o", ms=3.5, mfc="none", color=f"C{k}")
    ax[1].plot(prof["x"], prof["gas"][:, k], color=f"C{k}", label=s)
ax[1].set(xlabel="x (cm)", ylabel="mole fraction in the channel", title="Fig. 8: kinetic case")
d = f6[f6.curve == "dp_kPa"]
ax[2].plot(d.x_cm[::3], d.value[::3], "o", ms=3.5, mfc="none", color="C2")
ax[2].plot(prof["x"], prof["dp"], color="C2", label="pressure rise (kPa)")
ax[2].set(xlabel="x (cm)", ylabel="kPa", title="Fig. 6")
tw = ax[2].twinx()
tw.grid(False)
for curve, key, colour in (("Erev_channel_V", "e_channel", "C4"), ("Erev_interface_V", "e_wall", "C1")):
    d = f6[f6.curve == curve]
    tw.plot(d.x_cm[::3], d.value[::3], "o", ms=3.5, mfc="none", color=colour)
    tw.plot(prof["x"][1:], prof[key][1:], color=colour, label=curve.replace("_V", "").replace("Erev_", "E rev, "))
tw.set(ylabel="V", ylim=(0.4, 1.2))
ax[0].legend(fontsize=8)
ax[1].legend(fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.63))
h1, l1 = ax[2].get_legend_handles_labels()
h2, l2 = tw.get_legend_handles_labels()
ax[2].legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")
fig.tight_layout()
plt.show()
print("lines: this page; circles: DIGITISED model curves of the paper (every third station shown for i and Fig. 6)")
d = cur[cur.curve == "equilibrium"]
B["r3_eq_rms"] = float(np.sqrt(np.mean((eq.i_of_x(d.x_cm) - d.i_A_cm2) ** 2)))
print(f"equilibrium current against its drawn curve: rms {B['r3_eq_rms']:.3f} A/cm2")

# %% [markdown]
# Not used as data: Fig. 5 (the same run as Fig. 8, with small profiles through the anode), Fig. 7 (heat and power of
# that run) and the dashed species curves of Fig. 8 (equilibrium mole fractions). The page draws no verdict from them.

# %% [markdown]
# ### R4: what the kinetics are worth
#
# The question has a cap that needs no model. The feed carries a fixed charge, and the efficiency at a fixed voltage is
# proportional to the share of it that is used. The printed 39.2 % therefore fixes that share, whatever happens in the
# anode. Along the channel the page then compares the **current delivered up to a position $x$**, which is what a cell
# cut off at $x$ would give with the same feed and voltage. This is not the ratio of the local current densities at $x$.

# %%
def cap(efficiency, heat):
    """Largest relative gain any anode model can add to a run with this efficiency at 0.5 V."""
    return stream.charge * 0.5 / heat / efficiency - 1


corners = [(e, h) for e in (0.3915, 0.3925) for h in (stream.heat, stream.heat_25c)]
B["c10_low"], B["c10_high"] = min(cap(*c) for c in corners), max(cap(*c) for c in corners)
B["u_low"], B["u_high"] = 1 / (1 + B["c10_high"]), 1 / (1 + B["c10_low"])

fit, q_drawn = M.drawn_ratio(cur)
line, q_line = M.drawn_ratio(cur, "linear")
B["c9_235"], B["c9_exit"] = float(fit(2.35)), float(fit(5.0))
B["c9_peak"], B["c9_x"] = M.scanned_maximum(fit, 0.5, 5.0)
B["c9_route"] = max(abs(M.scanned_maximum(line, 0.5, 5.0)[0] - B["c9_peak"]), abs(line(5.0) - fit(5.0)))
B["c9_u"] = float(stream.utilisation(q_drawn(B["c9_x"])))
B["c9_u_exit"] = float(stream.utilisation(q_drawn(5.0)))

peak, x_peak = M.exact_peak(eq, kin)
B["c8_peak"], B["c8_x"], B["c8_exit"] = peak, x_peak, eq.charge(5.0) / kin.charge(5.0)
B["c8_u"] = stream.utilisation(kin.charge(x_peak))
B["c8_u_kin"], B["c8_u_eq"] = stream.utilisation(kin.charge(5.0)), stream.utilisation(eq.charge(5.0))
i_kin = M.CubicSpline(prof["x"], prof["i"])
B["r4_local_exit"] = float(eq.i_of_x(5.0) / i_kin(5.0))
B["r4_local_peak"], B["r4_local_x"] = M.scanned_maximum(lambda x: float(eq.i_of_x(x) / i_kin(x)), 0.1, 5.0)
_roots = find_roots(lambda x: float(eq.i_of_x(x) / i_kin(x)) - 1, 0.1, 5.0)["roots"]
assert len(_roots) == 1
B["r4_local_one"] = _roots[0]
B["r4_u_none"] = stream.utilisation(ref["none"].charge(5.0))
B["r4_u_shift"] = stream.utilisation(ref["shift"].charge(5.0))
say("**The cap (the paper's numbers and NIST heats of oxidation).** The feed carries <<q:.3f>> A. An efficiency "
    "between 39.15 and 39.25 % uses <<ul:.3f>> to <<uh:.3f>> of it (heats of oxidation at 25 °C and at 800 °C). No anode model can add more than "
    "<<cl:.1f>> to <<ch:.2f>> %. The paper itself notes that some H₂ is left in the exhaust, so the efficiency is a bit "
    "lower than the roughly 40 % of its Fig. 7 (p. A2437).\n\n"
    "**The drawn curves (no model).** Integrating the two current curves of Fig. 8, equilibrium has delivered "
    "<<dp:.3f>> times the kinetic charge at <<dx:.2f>> cm, where the kinetic case has used <<du:.0%>> of the fuel "
    "charge, and <<de:.3f>> times at the exit.\n\n"
    "**The page's model.** The ratio has its maximum, <<p:.4f>>, at <<x:.3f>> cm, with <<u:.0%>> of the charge used, "
    "and is <<e:.4f>> at the exit. The kinetic run uses <<uk:.3f>> of the charge in 5 cm, the equilibrium run "
    "<<ue:.3f>>.\n\n"
    "The local current densities behave differently: their ratio is largest, <<lp:.3f>>, at <<lx:.2f>> cm, passes 1 at "
    "<<l1:.2f>> cm and is <<le:.2f>> at the exit, where the equilibrium case has less fuel left. The paper "
    "already says that the equilibrium current is higher upstream and lower downstream, because of the higher H₂ and CO "
    "concentrations near the entrance (p. A2437).\n\n"
    "For scale: without any reaction in the anode 5 cm use <<un:.3f>> of the charge (at most the hydrogen of the feed), "
    "and with shift equilibrium but frozen methane <<us:.3f>>.",
    q=stream.charge, ul=B["u_low"], uh=B["u_high"], cl=100 * B["c10_low"], ch=100 * B["c10_high"], dp=B["c9_peak"],
    dx=B["c9_x"], du=B["c9_u"], de=B["c9_exit"], p=peak, x=x_peak, u=B["c8_u"], e=B["c8_exit"], uk=B["c8_u_kin"],
    ue=B["c8_u_eq"], lp=B["r4_local_peak"], lx=B["r4_local_x"], l1=B["r4_local_one"], le=B["r4_local_exit"],
    un=B["r4_u_none"], us=B["r4_u_shift"])

# %%
xr = np.linspace(0.05, 5, 199)
qk = kin.sol.sol(xr)[5]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(xr, eq.q_of_x(xr) / qk, "C3", label="equilibrium, this page")
ax[0].plot(xr[xr > 0.3], fit(xr[xr > 0.3]), "k--", lw=1.2, label="equilibrium, drawn curves of Fig. 8")
ax[0].plot(xr, ref["shift"].q_of_x(xr) / qk, "C2", label="shift only, methane frozen")
ax[0].plot(xr, ref["none"].q_of_x(xr) / qk, "C7", label="no reaction")
ax[0].plot(x_peak, peak, "C3o")
ax[0].axhline(1, color="k", lw=0.8)
ax[0].set(xlabel="channel length x (cm)", ylabel="current delivered up to x\nover the kinetic case", ylim=(0.45, 1.2))
ax[0].legend(fontsize=8, loc="lower left")
for q, label, c in ((qk, "kinetic", "C0"), (eq.q_of_x(xr), "equilibrium", "C3")):
    ax[1].plot(xr, stream.utilisation(q), color=c, label=label)
ax[1].axhspan(B["u_low"], B["u_high"], color="0.8", label="printed 39.2 %")
ax[1].set(xlabel="channel length x (cm)", ylabel="share of the fuel charge used")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# **How far the numbers depend on what the paper does not print.**

# %%
UNPRINTED = [k for k, _ in READINGS if not k.startswith("catalyst")]
_t = time.time()
own_k = M.LimitChannel(cell, stream, "equilibrium", ln_k=M.table_equilibrium(), nodes=6, steps=8)
B["r4_own_peak"], _, B["r4_own_exit"] = M.ratio_peak(own_k, prof)


def over_set(cases, extra=()):
    """Range of the largest and the final ratio over a list of runs."""
    peaks, exits = [c["peak"] for c in cases] + [e[0] for e in extra], [c["exit"] for c in cases] + [e[1] for e in extra]
    return dict(alt_peak_min=min(peaks), alt_peak_max=max(peaks), alt_exit_min=min(exits), alt_exit_max=max(exits))


OWN = [(B["r4_own_peak"], B["r4_own_exit"])]
B.update(over_set([CASES[k] for k in UNPRINTED], OWN))
half, twice, one = CASES["catalyst area x 0.5"], CASES["catalyst area x 2"], CASES["baseline, n = 20"]
B.update(as_half_peak=half["peak"], as_half_exit=half["exit"], as_twice_peak=twice["peak"], as_twice_exit=twice["exit"])


def area_flip(key, level):
    """Factor on the catalyst area at which a ratio crosses ``level``: parabola in ln(area) through three runs."""
    a = np.polyfit(np.log([0.5, 1.0, 2.0]), [half[key], one[key], twice[key]], 2)
    r = find_roots(lambda s: np.polyval(a, s) - level, np.log(0.5), np.log(2.0))["roots"]
    return float(np.exp(r[0])) if len(r) == 1 else np.nan


B["flip_peak"], B["flip_exit"] = area_flip("peak", 1.08), area_flip("exit", 1.05)
FLIP = [M.channel_case(make_cell, DATA, limit=eq, area_scale=B[k]) for k in ("flip_peak", "flip_exit")]
TIMES["own K and catalyst area"] = time.time() - _t
say("Over the <<n>> readings in the table above that keep the catalyst area (unprinted inputs, and the two exchange "
    "constants halved and doubled, which the authors fitted), and with Table I's own equilibrium constants in the equilibrium case (<<ok:.3f>>, exit "
    "<<oe:.3f>>), the maximum lies between <<a:.3f>> and <<b:.3f>> and the exit ratio between <<c:.3f>> and <<d:.3f>>. "
    "The inconsistency of R1 thus moves the headline by about one percentage point at the maximum and by <<do:.1f>> at the "
    "exit.\n\n"
    "**The printed catalyst area matters most.** With half of it the maximum is <<h:.3f>> (exit <<he:.3f>>), with twice "
    "<<t:.3f>> (exit <<te:.3f>>). The two thresholds used in the claims, above 1.08 at the maximum and below 1.05 at the "
    "exit, would be crossed at <<f1:.2f>> times and <<f2:.2f>> times the printed area; runs at these areas give "
    "<<r1:.4f>> and <<r2:.4f>>.",
    n=len(UNPRINTED), ok=B["r4_own_peak"], oe=B["r4_own_exit"], a=B["alt_peak_min"], b=B["alt_peak_max"],
    c=B["alt_exit_min"], d=B["alt_exit_max"], do=100 * abs(B["r4_own_exit"] - B["c8_exit"]), h=half["peak"],
    he=half["exit"], t=twice["peak"], te=twice["exit"], f1=B["flip_peak"], f2=B["flip_exit"], r1=FLIP[0]["peak"],
    r2=FLIP[1]["exit"])

# %%
_t = time.time()


def refit(target, n_par=2, start=None):
    """Refit factors on i*_H2, i*_O2 (and the diffusivities) in the equilibrium case to a current profile."""
    return M.refit_equilibrium(lambda a, b, d=1.0: make_cell(i_h2_scale=a, i_o2_scale=b, d_scale=d), stream, target,
                               start, n_par)


def methane_miss(run, gas):
    """Root-mean-square distance of the channel methane of a refitted equilibrium case from ``gas`` at the stations."""
    return float(np.sqrt(np.mean((run.gas(run.q_of_x(M.STATIONS))[:, 1] - gas[:, 1]) ** 2)))


fit2, B["c13_before"], B["c13_after"], run2 = refit(prof["i"])
fit3, _, B["c13_three"], run3 = refit(prof["i"], 3)
B["c13_d"], B["c13_ch4"] = fit3[2], methane_miss(run3, prof["gas"])
B["c13_peak2"], _, _ = M.ratio_peak(run2, prof)
B["c13_peak3"], _, B["c13_exit3"] = M.ratio_peak(run3, prof)


def refitted_ends(d_scale):
    """Fig. 4 with the refitted exchange constants and a factor on the diffusivities, by the initial-value route."""
    def end(x_h2, volt, **kw):
        gas = np.array([[x_h2, 0, 1 - x_h2, 0, 0]])
        return float(M.limit_anode(make_cell(d_scale=d_scale, **kw), gas, volt, "none")[0][0])
    out = {k: end(*at, i_h2_scale=fit3[0], i_o2_scale=fit3[1]) for k, at in zip(("c13_f25", "c13_f50"), DRAWN_ENDS)}
    out["c13_fig4"] = max(out["c13_f25"] / drawn4[0], out["c13_f50"] / drawn4[1])
    out.update({f"c13_{k}": end(*p[:2]) for k, p in MEASURED_ENDS.items()})
    return out


def halfway(d_scale=1.0):
    """Model at the measured halfway points of Fig. 4 with a factor on the diffusivities only, by the same route."""
    c = make_cell(d_scale=d_scale)
    return {k: float(M.limit_anode(c, np.array([[x, 0, 1 - x, 0, 0]]), v, "none")[0][0])
            for k, (x, v, _) in MEASURED_HALF.items()}


def measured_misses(ends, half, fuller_ends, fuller_half):
    """Distances from the measured points of Fig. 4: the lower diffusivities (first two arguments) and the Fuller values.

    ``c13_n_lower`` counts the points, of six ends and six halfway points, at which the lower diffusivities are closer.
    """
    def miss(model, points):
        return np.array([abs(model[k] - p[2]) for k, p in points.items()])
    h, hf = miss(half, MEASURED_HALF), miss(fuller_half, MEASURED_HALF)
    closer = np.concatenate([miss(ends, MEASURED_ENDS) < miss(fuller_ends, MEASURED_ENDS), h < hf])
    return dict(c13_end=max(abs(ends[k] - MEASURED_ENDS[k][2]) for k in DILUTED), c13_half_low=h.min(), c13_half_high=h.max(),
                c13_fuller_low=hf.min(), c13_fuller_high=hf.max(), c13_n_lower=int(closer.sum()))


B.update(refitted_ends(fit3[2]))
half_fuller, half_low = halfway(), halfway(fit3[2])
B.update(measured_misses({k: B[f"c13_{k}"] for k in MEASURED_ENDS}, half_low,
                         {k: B[f"r2_{k}"] for k in MEASURED_ENDS}, half_fuller))
CASES["refitted diffusivities"] = M.channel_case(make_cell, DATA, d_scale=fit3[2])
B["c13_both"] = CASES["refitted diffusivities"]["peak"]
B["c13_both_exit"], B["c13_both_u"] = (CASES["refitted diffusivities"][k] for k in ("exit", "util"))
assert fit2[0] > 100 and fit3[0] > 100
TIMES["refits"] = time.time() - _t
say("**Can other constants hide the difference?** Fitted to the kinetic current profile, the equilibrium case with free "
    "exchange constants $i^*_{H_2}$ and $i^*_{O_2}$ goes from <<b:.3f>> to <<a:.3f>> A/cm² (rms; reading error of the "
    "figure 0.02), so the two exchange constants cannot do it. The constant $i^*_{H_2}$ grows to more than 100 "
    "times its value (here <<h:.0f>>) and is not determined: the anode overpotential no longer matters there.\n\n"
    "**With the diffusivities free as well they can. The computed curves of the paper's Fig. 4 exclude that refit; the measured "
    "ones agree with neither set of diffusivities and lie closer to the lower ones at <<n9:d>> of the 12 points "
    "compared.** With both exchange "
    "constants refitted as well ($i^*_{H_2}$ more than 100 times its value, $i^*_{O_2}$ <<o3:.2f>> times) and "
    "diffusivities <<d:.2f>> times the Fuller values the equilibrium case follows the kinetic current to <<t:.3f>> A/cm², within the "
    "reading error, and the excess is gone (largest ratio <<p3:.3f>>, exit <<e3:.3f>>). With these constants the computed "
    "curves of Fig. 4 would end at <<f25:.2f>> and <<f50:.2f>> A/cm² (25 and 50 % H₂) instead of the drawn <<d25>> and "
    "<<d50>>, and the paper uses the \"physical and electrochemical parameters of this MEA model\" for the channel too "
    "(p. A2435). The refitted case also misses the methane in the channel by <<m:.3f>> (rms mole fraction; reading error "
    "0.003). With the factor <<d:.2f>> in both cases the largest ratio is <<both:.3f>> and the exit "
    "ratio <<be:.3f>>, because the kinetic case then uses <<bu:.2f>> of the charge.\n\n"
    "For a real cell the question is open. The table compares the six curves of Jiang and Virkar in the upper panel of Fig. 4 "
    "with the model at the same voltage (A/cm², exchange constants of the paper; 100 % H₂ is run as 98 %).\n\n"
    "| H₂ | end, V | measured | Fuller | Fuller × <<d:.2f>> | halfway, V | measured | Fuller | Fuller × <<d:.2f>> |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
    + "\n".join(f"| {'100' if k == 'm98' else k[1:]} % | {v:.2f} | {i:.2f} | {B['r2_' + k]:.2f} | {B['c13_' + k]:.2f} | "
                f"{MEASURED_HALF[k][1]:.2f} | {MEASURED_HALF[k][2]:.2f} | {half_fuller[k]:.2f} | {half_low[k]:.2f} |"
                for k, (_, v, i) in MEASURED_ENDS.items())
    + "\n\nFor 85 % H₂ and less the lower diffusivities come close to the measured ends (largest distance <<me:.2f>> A/cm²), "
    "and the Fuller values are too high (smallest excess <<fe:.2f>>); for 100 % H₂ the Fuller value is the closer one. Halfway the lower diffusivities miss "
    "every curve, by <<h0:.2f>> to <<h1:.2f>>, and the Fuller values miss by <<g0:.2f>> to <<g1:.2f>>. A measured current profile alone therefore identifies the reforming "
    "model only when the diffusivities are known independently.",
    b=B["c13_before"], a=B["c13_after"], h=fit2[0], o3=fit3[1], d=fit3[2], t=B["c13_three"], p3=B["c13_peak3"], e3=B["c13_exit3"],
    m=B["c13_ch4"], f25=B["c13_f25"], f50=B["c13_f50"], d25=drawn4[0], d50=drawn4[1], both=B["c13_both"],
    be=B["c13_both_exit"], bu=B["c13_both_u"], me=B["c13_end"], fe=B["r2_end_low"], h0=B["c13_half_low"],
    h1=B["c13_half_high"], g0=B["c13_fuller_low"], g1=B["c13_fuller_high"], n9=B["c13_n_lower"])

# %% [markdown]
# ### R5: why the kinetics count, and where

# %%
def farthest_approach(gas_at, x=np.linspace(0.5, 5.0, 46)):
    """Q/K of reforming in the channel gas at stations from 0.5 cm to the exit: the largest value and all values."""
    values = np.array([float(M.approach(gas_at(v), LN_K)[0]) for v in x])
    return values.max(), values


B["c11_max"], q_smr = farthest_approach(lambda x: kin.gas(kin.sol.sol(x)))
stations = np.linspace(0.5, 5.0, 46)
q_wgs = np.array([float(M.approach(kin.gas(kin.sol.sol(x)), LN_K)[1]) for x in stations])
inside = max(float(M.approach(kin.at(x)[1]["c"], LN_K)[0].max()) for x in np.linspace(0.5, 5.0, 10))
B["c11_inside"] = inside

mech = M.SurfaceMechanism()
rate, slope = mech(M.TEST_GAS[None])


def reaction_order(species):
    """d ln(methane consumption)/d ln(p) of one species at the test gas."""
    k = M.SPECIES.index(species)
    return slope[0, 1, k] * M.TEST_GAS[k] / rate[0, 1]


B["c12_order"] = reaction_order("CH4")
B["c12_control"] = mech.rate_control(M.TEST_GAS, (27, 28))
SHARE_GAS = {x: kin.gas(kin.sol.sol(x)) for x in (0.0, 4.0)}


def half_shares(area=1.0):
    """Methane consumed next to the channel, at the gas of x = 0 and x = 4 cm of the baseline run."""
    a = M.AnodeFV(make_cell(area_scale=area), M.SurfaceMechanism(), 40)
    return [M.near_half_share(a, SHARE_GAS[x]) for x in (0.0, 4.0)]


B["r5_share_0"], B["r5_share_4"] = half_shares()
say("In the channel gas the reforming quotient reaches <<q:.4f>> of its equilibrium constant between 0.5 and 5 cm, "
    "and falls along the channel; inside the anode it stays below <<qi:.4f>> at ten stations. The shift "
    "reaction is close to equilibrium in comparison, between <<w0:.2f>> and <<w1:.2f>>. So methane reforms almost "
    "irreversibly, and its rate matters as long as there is methane. The paper says that reforming persists until CH₄ and CO "
    "are largely consumed by about 3 cm (p. A2436).\n\n"
    "At the test gas the consumption is first order in methane (<<o:.4f>>) and <<c:.0%>> controlled by one pair of steps, "
    "the dissociation of adsorbed methane (27 and 28).\n\n"
    "The reaction uses the whole thickness: the half of the anode next to the channel accounts for <<s0:.0%>> of "
    "the anode's methane consumption at the inlet and <<s4:.0%>> at 4 cm.",
    q=B["c11_max"], qi=np.ceil(inside * 1e4) / 1e4, w0=q_wgs.min(), w1=q_wgs.max(), o=B["c12_order"],
    c=B["c12_control"], s0=B["r5_share_0"], s4=B["r5_share_4"])

fig, ax = plt.subplots(1, 3, figsize=(13, 3.7))
ax[0].semilogy(stations, q_smr, "C0", label="reforming, kinetic")
ax[0].semilogy(stations, q_wgs, "C1", label="shift, kinetic")
ax[0].axhline(1, color="k", lw=0.8)
ax[0].set(xlabel="x (cm)", ylabel="Q/K in the channel gas")
ax[0].legend(fontsize=8)
for a, x in zip(ax[1:], (1.0, 4.0)):
    s = kin.at(x)[1]
    for name in ("Ni", "H", "COs", "O"):
        a.plot(1e4 * s["y"], s["theta"][:, M.SURFACE.index(name)], label={"COs": "CO", "Ni": "free Ni"}.get(name, name))
    a.set(xlabel="depth in the anode (µm)", ylabel="coverage", title=f"x = {x:.0f} cm", ylim=(0, 0.85))
    a.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R6: why the pressure rises towards the electrolyte
#
# The paper attributes the rise of Fig. 6 mainly to the oxygen added through the electrolyte and the flow resistance of
# the pores (pp. A2436-A2437). In moles nothing is added at the electrolyte: one H₂ goes in for each H₂O that comes
# out. The added mass appears as the higher molar mass of steam, and the resistance that depends on it is Knudsen
# friction with the pore walls. The page removes one ingredient at a time at the same current.

# %%
def pressures():
    """The inlet pressure rise with one ingredient changed at a time, finite volumes with n = 40."""
    return M.inlet_pressures(lambda c, m: M.AnodeFV(c, m, 40), make_cell)


dp = pressures()
B["c14_h2"], B["c14_h2o"] = dp["dp_kpa_inlet_equal_dk_h2"], dp["dp_kpa_inlet_equal_dk_h2o"]
B["c14_base"], B["c14_no_reaction"] = dp["dp_kpa_inlet"], dp["dp_kpa_inlet_no_reaction"] / dp["dp_kpa_inlet"]
B["c14_no_darcy"] = dp["dp_kpa_inlet_no_darcy"] / dp["dp_kpa_inlet"]
say("At the inlet the rise is <<b:.2f>> kPa. If every species had the Knudsen coefficient of H₂ it would be <<h:.2f>> "
    "kPa, with that of H₂O <<w:.2f>> kPa. **So the rise is Knudsen friction: at the electrolyte, where the net molar flux is zero, "
    "heavy steam leaves against light hydrogen.** Without surface reactions the rise is <<n:.1%>> larger, and without viscous flow "
    "<<d:.1%>> larger, so the pressure-driven flow relieves it a little.",
    b=B["c14_base"], h=B["c14_h2"], w=B["c14_h2o"], n=B["c14_no_reaction"] - 1, d=B["c14_no_darcy"] - 1)

# %% [markdown]
# ### R7: 0.8 V and 25 cm, a limit of the method
#
# At 0.8 V the paper gives an efficiency of "nearly 60%" with a cell "nearly 25 cm long" (p. A2437). The voltage now
# stops the cell before the fuel is used up, close to chemical equilibrium.

# %%
_t = time.time()
long_kin = M.KineticChannel(M.AnodeFV(cell, M.SurfaceMechanism(), 20), stream, 0.8, 25.0, max_step=2.0)
long_eq = {k: M.LimitChannel(cell, stream, "equilibrium", 0.8, 25.0, nodes=6, steps=8, ln_k=v)
           for k, v in (("nist", LN_K), ("own", M.table_equilibrium()))}
TIMES["0.8 V"] = time.time() - _t


def long_efficiencies(length=25.0):
    """Efficiency (%) at 0.8 V: kinetic, equilibrium with NIST constants, equilibrium with those of Table I."""
    return {f"r7_{k}": 100 * stream.efficiency(r.charge(length), 0.8)
            for k, r in (("kin", long_kin), ("nist", long_eq["nist"]), ("own", long_eq["own"]))}


B.update(long_efficiencies())
say("The kinetic case gives <<k:.2f>> %. The equilibrium case gives <<n:.2f>> % with NIST constants and <<o:.2f>> % with "
    "the constants implied by Table I. **The sign of the difference depends on which constants are used**, so at these "
    "conditions it shows the inconsistency of R1 and not the value of the kinetics. With different "
    "equilibrium constants in the two cases, equilibrium is not an upper bound.",
    k=B["r7_kin"], n=B["r7_nist"], o=B["r7_own"])

# %% [markdown]
# ## Validation
#
# None of these checks uses the drawn curves.
#
# - 125 check values from a separate program.
# - The finite-volume anode against collocation on n = 20, 40 and 80, with Richardson extrapolation.
# - The finite-volume anode against the initial-value route, without reaction and with fast global reactions.
# - The finite-volume channel against the collocation channel.
# - The exact Jacobian against differences, the element fluxes, and the count of coverage restarts.

# %%
def current_on(n, **kw):
    """Current at the test gas and 0.5 V on ``n`` cells."""
    return M.AnodeFV(cell, M.SurfaceMechanism(), n, **kw).solve(M.TEST_GAS, 0.5)["i"]


def order_study(ns=(20, 40, 80), **kw):
    """Self-convergence order, values and second-order Richardson value of the two finest grids."""
    study = observed_orders(lambda n: current_on(n, **kw), ns)
    v = list(study["values"])
    return float(study["orders"][-1]), v, v[-1] + (v[-1] - v[-2]) / 3


ORDER_WINDOW = (1.9, 2.1)                                 # planned window
exact_i = CHECK["i_kin_test"]
B["c15_order"], ladder, rich = order_study()
finer = [order_study(ns)[0] for ns in ((40, 80, 160), (80, 160, 320))]
B["c15_two_point"] = order_study(wall_points=2)[0]


def in_window(order):
    """1 when an order lies in the planned window."""
    return int(ORDER_WINDOW[0] < order < ORDER_WINDOW[1])


B["c15_hit"] = in_window(B["c15_order"])
B["c15_rich"] = abs(rich / exact_i - 1)
again = M.AnodeFV(cell, M.SurfaceMechanism(), 80)
again.solve(M.TEST_GAS * np.array([0.9, 1.1, 1, 1, 1]), 0.5)
noise = abs(again.solve(M.TEST_GAS, 0.5)["i"] - ladder[-1])
B["c15_roundoff"] = abs(ladder[-1] - ladder[-2]) / max(noise, 1e-15)
order_exact = np.log2((np.array(ladder[:-1]) - exact_i) / (np.array(ladder[1:]) - exact_i))
say("| n | i (A/cm²) | relative to collocation |\n|---|---|---|\n"
    + "\n".join(f"| {n} | {v:.7f} | {v / exact_i - 1:.1e} |" for n, v in zip((20, 40, 80), ladder))
    + f"\n| extrapolated (40, 80) | {rich:.7f} | below 1e-6 (here {rich / exact_i - 1:.1e}) |\n\n"
    "**The order misses its planned window.** The self-convergence order on 20, 40 and 80 cells is <<o:.3f>>; the "
    "window set beforehand was <<a>> to <<b>>. On finer triples it is <<f1:.3f>> (40, 80, 160) and <<f2:.3f>> (80, 160, "
    "320), so it falls towards 2. The orders of the error against the collocation value are <<e1:.2f>> and <<e2:.2f>>. "
    "The cause is the wall gradient: `construct_grad` uses the wall value and two cells, and this one-sided formula has "
    "an error term of another order than the interior. The same model with a two-point wall gradient gives <<t:.3f>>. "
    "The limit is not affected: the extrapolated current agrees with collocation.",
    o=B["c15_order"], a=ORDER_WINDOW[0], b=ORDER_WINDOW[1], f1=finer[0], f2=finer[1], e1=order_exact[0],
    e2=order_exact[1], t=B["c15_two_point"])

# %%
LIMITS = M.limit_gases(M.TEST_GAS, LN_K)


def limit_gap(tag, chemistry, **kw):
    """Relative gap in the current between finite volumes (n = 40) and the initial-value route."""
    return abs(M.AnodeFV(cell, chemistry, 40, **kw).solve(LIMITS[tag][1][0], 0.5)["i"] / CHECK[f"i_{tag}_test"] - 1)


B["c16_none"] = limit_gap("none", M.NoReaction())
B["c16_fast"] = limit_gap("equil", M.GlobalReactions(LN_K, 0.1))


def channel_gap(run):
    """Relative gap in the charge used between a finite-volume channel and the collocation channel."""
    return abs(stream.utilisation(run.charge(5.0)) / CHECK["util_kin"] - 1)


B["fv_channel"] = channel_gap(kin)


def jacobian_gap(**kw):
    """Largest mismatch of the Jacobian against central differences at a state away from the solution."""
    a = M.AnodeFV(cell, M.SurfaceMechanism(), 20)
    a.solve(M.TEST_GAS, 0.5)
    b = M.AnodeFV(cell, M.SurfaceMechanism(), 20, **kw)
    return check_jacobian(lambda z: b.residual(z, M.TEST_GAS, e_cell=0.5), a.z * 1.01)["max_rel_error"]


B["jac_err"] = jacobian_gap()
flux = at_test["flux"] @ M.ELEMENTS.T * 2 * M.F * cell.ct / at_test["i"]
B["id_elements"] = np.abs(flux - np.array([0.0, 0.0, -1.0])).max()
B["id_eff"] = abs(base["eff"] / 100 / (CHECK["eff_cap_0p5"] * base["util"]) - 1)
scaled = M.channel_case(make_cell, DATA, length=10.0, u0=60.0)
B["id_length"] = abs(scaled["util"] / one["util"] - 1)
B["restarts"] = sum(c["restarts"] for c in [base, scaled, *CASES.values()]) + long_kin.restarts
print(f"no reaction, n = 40, against the initial-value route: {B['c16_none']:.1e} (window 1e-4)")
print(f"fast global reactions, n = 40: {B['c16_fast']:.1e} (window 5e-4)")
print(f"channel, finite volumes n = 40 against collocation, charge used in 5 cm: {B['fv_channel']:.1e} (window 1e-4)")
print(f"coverage restarts in {len(CASES) + 3} finite-volume channel runs: {B['restarts']}; "
      f"{kin.evaluations} anode solves in the baseline channel")
print("identities that hold by construction:")
print(f"  element fluxes C 0, H 0, O -i/2F at every face: below 1e-9 (here {B['id_elements']:.0e})")
print(f"  efficiency = cap x share of the charge used: below 1e-12 (here {B['id_eff']:.0e})")
print(f"  channel length and feed velocity enter as L/u0 only (10 cm at 60 cm/s): below 1e-5 (here {B['id_length']:.0e})")
print("  without reaction the share used cannot pass the hydrogen of the feed: "
      f"{B['r4_u_none']:.5f} against {M.FEED[0] * M.N_EL[0] / (M.FEED @ M.N_EL):.5f}")

# %% [markdown]
# ### Claims and the defects that break them

# %%
SPEC = [  # (claim, kind, options)
    ("c1_match", "exact", dict(margin="c1_margin", min_margin=0.02, note="printed numbers of Eq. 41 met after rounding, of 4")),
    ("c2_closed", "bound", dict(max=1e-3, basis="chosen", note="five loops of Table I, largest |ln|")),
    ("c2_hco", "bound", dict(max=-0.1, basis="chosen", note="HCO loop, ln at 1073 K")),
    ("c4_gap", "bound", dict(max=0.005, basis="chosen", note="inlet gas against equilibrium of 60/40")),
    ("c5_eff", "bound", dict(min=38.7, max=39.7, basis="chosen", note="efficiency within 0.5 points of 39.2 %")),
    ("c5_25c", "value", dict(rtol=0.001, unit="%", note="efficiency with the heats of oxidation at 25 C")),
    ("c5_low", "bound", dict(min=38.7, max=39.7, basis="chosen", note="lowest over the readings")),
    ("c5_high", "bound", dict(min=38.7, max=39.7, basis="chosen", note="highest over the readings")),
    ("c6_e_wall", "bound", dict(max=0.010, basis="chosen", note="V, rms against Fig. 6")),
    ("c6_dp", "bound", dict(max=0.5, basis="chosen", note="kPa, rms against Fig. 6")),
    ("c7_species", "bound", dict(max=0.006, basis="chosen", note="largest species rms against Fig. 8")),
    ("c7_plain_co", "bound", dict(min=0.008, basis="chosen", note="CO rms with the sticking coefficients as printed")),
    ("c8_peak", "bound", dict(min=1.08, basis="chosen", note="largest charge ratio equilibrium/kinetic")),
    ("c8_exit", "bound", dict(max=1.05, basis="chosen", note="the ratio at 5 cm")),
    ("c8_x", "value", dict(rtol=0.01, unit="cm")), ("c8_u", "value", dict(rtol=0.005)),
    ("c9_235", "bound", dict(min=1.08, basis="chosen", note="drawn curves, 2.35 cm")),
    ("c9_exit", "bound", dict(max=1.05, basis="chosen", note="drawn curves, 5 cm")),
    ("c9_peak", "value", dict(rtol=0.005)), ("c9_u", "value", dict(rtol=0.01)),
    ("c9_route", "bound", dict(max=1e-3, basis="chosen", note="two integrations of the drawn curves")),
    ("c10_low", "bound", dict(min=0.0, max=0.055, basis="chosen", note="cap, most favourable corner")),
    ("c10_high", "bound", dict(max=0.054, basis="chosen", note="cap, over heats at 25 and 800 C and 39.15-39.25 %")),
    ("u_low", "value", dict(rtol=0.002)), ("u_high", "value", dict(rtol=0.002)),
    ("c11_max", "bound", dict(max=0.01, basis="chosen", note="Q/K of reforming, channel gas, 0.5 to 5 cm")),
    ("c11_inside", "bound", dict(max=0.01, basis="chosen", note="the same inside the anode, ten stations")),
    ("c12_order", "bound", dict(min=0.98, max=1.02, basis="chosen", note="order in methane, test gas")),
    ("c12_control", "bound", dict(min=0.6, basis="chosen", note="rate control of steps 27/28, test gas")),
    ("c13_after", "bound", dict(min=0.05, basis="chosen", note="A/cm2, equilibrium with two refitted constants")),
    ("c13_three", "value", dict(rtol=0.05, unit="A/cm2", note="diffusivities refitted as well: within reading error")),
    ("c13_d", "value", dict(rtol=0.02, note="factor on the diffusivities in that refit")),
    ("c13_ch4", "bound", dict(min=0.02, basis="chosen", note="channel methane of that refit against the kinetic run")),
    ("c13_peak3", "value", dict(rtol=0.005)), ("c13_exit3", "value", dict(rtol=0.005)),
    ("c13_f25", "value", dict(rtol=0.02, unit="A/cm2", note="that refit on Fig. 4, 25 % H2")),
    ("c13_f50", "value", dict(rtol=0.02, unit="A/cm2", note="that refit on Fig. 4, 50 % H2")),
    ("c13_fig4", "bound", dict(max=0.7, basis="chosen", note="the larger of the two over the drawn end points")),
    ("c13_m20", "value", dict(rtol=0.02, unit="A/cm2", note="20 % H2 at 0.14 V, refitted diffusivities only")),
    ("c13_both", "value", dict(rtol=0.002, note="largest ratio, refitted diffusivities in both cases")),
    ("c13_both_exit", "value", dict(rtol=0.002, note="exit ratio, refitted diffusivities in both cases")),
    ("c13_both_u", "value", dict(rtol=0.005, note="share of the charge the kinetic case then uses")),
    ("c13_end", "value", dict(rtol=0.1, unit="A/cm2", note="measured ends, 85 % H2 and less, refitted diffusivities only")),
    ("c13_half_low", "value", dict(rtol=0.1, unit="A/cm2", note="smallest miss at the measured halfway points, same")),
    ("c13_half_high", "value", dict(rtol=0.05, unit="A/cm2", note="largest miss at the measured halfway points, same")),
    ("c13_fuller_low", "value", dict(rtol=0.2, unit="A/cm2", note="smallest miss at the measured halfway points, Fuller values")),
    ("c13_fuller_high", "value", dict(rtol=0.05, unit="A/cm2", note="largest miss at the measured halfway points, Fuller values")),
    ("c13_n_lower", "value", dict(rtol=0.01, note="of 12 measured points, those closer to the lower diffusivities")),
    ("r2_end_low", "value", dict(rtol=0.05, unit="A/cm2", note="Fuller minus measured ends, 85 % H2 and less, smallest")),
    ("f4_low", "value", dict(rtol=0.01, note="Fig. 4, 50 % H2: computed over measured current, smallest")),
    ("f4_high", "value", dict(rtol=0.01, note="Fig. 4, 50 % H2: computed over measured current, largest")),
    ("c13_before", "value", dict(rtol=0.02, unit="A/cm2")),
    ("c14_h2", "bound", dict(max=1.0, basis="chosen", note="kPa, all Knudsen coefficients as H2")),
    ("c14_h2o", "bound", dict(max=1.0, basis="chosen", note="kPa, all Knudsen coefficients as H2O")),
    ("c14_no_reaction", "bound", dict(min=0.9, max=1.1, basis="chosen", note="pressure rise without reaction, relative")),
    ("c14_base", "value", dict(rtol=0.005, unit="kPa")), ("c14_no_darcy", "value", dict(rtol=0.01)),
    ("c15_rich", "bound", dict(max=1e-6, basis="chosen", note="Richardson(40, 80) against collocation")),
    ("c15_order", "value", dict(rtol=0.01, note="order on 20-40-80; MISSES the planned window 1.9 to 2.1")),
    ("c15_hit", "exact", dict(note="0: the planned order window is missed")),
    ("c15_two_point", "value", dict(rtol=0.01, note="the order with two-point wall gradients")),
    ("c15_roundoff", "bound", dict(min=1e3, basis="theory", note="finest ladder step over the solver scatter")),
    ("c16_none", "bound", dict(max=1e-4, basis="chosen", note="no reaction, n = 40")),
    ("c16_fast", "bound", dict(max=5e-4, basis="chosen", note="fast global reactions, n = 40")),
    ("fv_channel", "bound", dict(max=1e-4, basis="chosen", note="charge used in 5 cm, n = 40 against collocation")),
    ("jac_err", "bound", dict(max=1e-5, basis="tolerance", note="check_jacobian, n = 20; central-difference error")),
    ("restarts", "exact", dict(note="failed warm starts of the coverages, all finite-volume channel runs")),
    ("r2_i25", "value", dict(rtol=0.01, unit="A/cm2")), ("r2_i50", "value", dict(rtol=0.01, unit="A/cm2")),
    ("r2_i75", "value", dict(rtol=0.01, unit="A/cm2")), ("r2_i98", "value", dict(rtol=0.01, unit="A/cm2")),
    ("r2_m20", "value", dict(rtol=0.01, unit="A/cm2", note="20 % H2 at 0.14 V, Fuller diffusivities")),
    *[(f"r2_m{p}", "value", dict(rtol=0.01, unit="A/cm2", note=f"measured end at {p} % H2, Fuller diffusivities"))
      for p in (32, 50, 68, 85, 98)],
    *[(f"c13_m{p}", "value", dict(rtol=0.01, unit="A/cm2", note=f"measured end at {p} % H2, refitted diffusivities only"))
      for p in (32, 50, 68, 85, 98)],
    ("r3_i_rms", "value", dict(rtol=0.05, unit="A/cm2")), ("r3_eq_rms", "value", dict(rtol=0.05, unit="A/cm2")),
    ("r3_i_exit", "value", dict(rtol=0.01, unit="A/cm2")), ("r3_dp_in", "value", dict(rtol=0.01, unit="kPa")),
    ("r3_dp_out", "value", dict(rtol=0.01, unit="kPa")),
    ("c8_u_kin", "value", dict(rtol=0.001)), ("c8_u_eq", "value", dict(rtol=0.001)),
    ("r4_u_none", "value", dict(rtol=0.001)), ("r4_u_shift", "value", dict(rtol=0.001)),
    ("r4_local_peak", "value", dict(rtol=0.005)), ("r4_local_one", "value", dict(rtol=0.01, unit="cm")),
    ("r4_local_exit", "value", dict(rtol=0.01)),
    ("r4_own_peak", "value", dict(rtol=0.002)), ("r4_own_exit", "value", dict(rtol=0.001)),
    ("alt_peak_min", "value", dict(rtol=0.002)), ("alt_peak_max", "value", dict(rtol=0.002)),
    ("alt_exit_min", "value", dict(rtol=0.002)), ("alt_exit_max", "value", dict(rtol=0.002)),
    ("as_half_peak", "value", dict(rtol=0.002)), ("as_half_exit", "value", dict(rtol=0.002)),
    ("as_twice_peak", "value", dict(rtol=0.002)), ("as_twice_exit", "value", dict(rtol=0.002)),
    ("flip_peak", "value", dict(rtol=0.02)), ("flip_exit", "value", dict(rtol=0.02)),
    ("r5_share_0", "value", dict(rtol=0.01)), ("r5_share_4", "value", dict(rtol=0.01)),
    ("r7_kin", "value", dict(rtol=0.001, unit="%")), ("r7_nist", "value", dict(rtol=0.001, unit="%")),
    ("r7_own", "value", dict(rtol=0.001, unit="%")),
    ("r2_blind", "bound", dict(max=1e-8, basis="identity", structural=True, note="no carbon, no net surface rate")),
    ("id_elements", "bound", dict(max=1e-9, basis="identity", structural=True, note="C 0, H 0, O -i/2F")),
    ("id_eff", "bound", dict(max=1e-12, basis="identity", structural=True, note="efficiency = cap x charge used")),
    ("id_length", "bound", dict(max=1e-5, basis="identity", structural=True, note="L/u0 only; channel tolerance")),
]
for k in ("smr", "wgs", "h2o"):
    SPEC.append((f"c3_{k}", "bound", dict(min=0.02, max=0.693, basis="chosen",
                                          note="|ln(K implied by Table I / NIST)|: within a factor 2, not equal")))
    SPEC.append((f"k_{k}", "value", dict(rtol=0.005)))
for name, kind, opt in SPEC:
    opt = dict(opt)
    if isinstance(opt.get("margin"), str):
        opt["margin"] = float(B[opt["margin"]])
    x = int(B[name]) if kind == "exact" else float(B[name])
    getattr(claims, kind)(name, x, **opt)

# %%
_t = time.time()


def case_claims(c):
    """The claims a kinetic channel run feeds."""
    return dict(c5_eff=c["eff"], c5_25c=100 * c["stream"].charge * 0.5 / c["stream"].heat_25c * c["util"],
                c6_e_wall=c["e_wall"], c6_dp=c["dp"], c7_species=c["species"], r3_i_rms=c["i"],
                r3_i_exit=c["prof"]["i"][-1], r3_dp_in=c["prof"]["dp"][0], r3_dp_out=c["prof"]["dp"][-1],
                c8_u_kin=c["util"])


def with_case(c, name):
    """The baseline sets with one more run in them."""
    e = effs + [c["eff"]]
    return dict(c5_low=min(e), c5_high=max(e),
                **(over_set([CASES[k] for k in UNPRINTED] + [c], OWN) if name == "area" else {}))


def no_leak_row():
    c = CASES["no leakage in the channel"]
    lim = c["limit"]
    local = lambda x: float(lim.i_of_x(x) / M.CubicSpline(c["prof"]["x"], c["prof"]["i"])(x))
    root = find_roots(lambda x: local(x) - 1, 0.1, 5.0)["roots"][0]
    d = cur[cur.curve == "equilibrium"]
    return dict(**case_claims(c), c8_u_eq=stream.utilisation(lim.charge(5.0)), r4_local_one=root,
                r4_local_exit=local(5.0), r3_eq_rms=float(np.sqrt(np.mean((lim.i_of_x(d.x_cm) - d.i_A_cm2) ** 2))))


def shift_row():
    lim = ref["shift"]
    p, x, e = M.ratio_peak(lim, prof)
    local = [float(lim.i_of_x(v) / i_kin(v)) for v in np.linspace(0.1, 5, 200)]
    return dict(c8_peak=p, c8_x=x, c8_u=stream.utilisation(kin.charge(x)), r4_local_peak=max(local))


def area_row(c):
    return dict(**case_claims(c), c8_exit=c["exit"], **with_case(c, "area"))


def drawn_row(dashed):
    f = M.drawn_ratio(cur, dashed=dashed)[0]
    return dict(c9_235=float(f(2.35)), c9_exit=float(f(5.0)), c9_peak=M.scanned_maximum(f, 0.5, 5.0)[0],
                c9_route=abs(float(line(5.0) - f(5.0))))


def eff_row(printed):
    caps = [cap(printed, h) for h in (stream.heat, stream.heat_25c)]
    return dict(c10_low=min(caps), c10_high=max(caps), u_low=1 / (1 + max(caps)), u_high=1 / (1 + min(caps)))


def scale_row(scale):
    g = table_mismatch(scale)
    loop = M.loop_closures(scale=scale)
    return dict(**{f"c3_{k}": abs(v) for k, v in zip(("smr", "wgs", "h2o"), g)},
                **{f"k_{k}": np.exp(v) for k, v in zip(("smr", "wgs", "h2o"), g)},
                c2_closed=max(abs(v) for k, v in loop.items() if k != "HCO"), c2_hco=loop["HCO"])


def no_reaction_no_darcy():
    c = make_cell(darcy=0.0)
    d = M.AnodeFV(c, M.NoReaction(), 40).solve(M.FEED, i_set=dp["i_inlet"])["dp"]
    return dict(c14_no_reaction=d / dp["dp_kpa_inlet"], c14_no_darcy=d / dp["dp_kpa_inlet"])


def unequal_knudsen():
    d = M.AnodeFV(make_cell(), M.SurfaceMechanism(), 40).solve(M.FEED, i_set=dp["i_inlet"])["dp"]
    return dict(c14_h2=d, c14_h2o=d)


def last_cell():
    o, v, r = order_study(electrode="cell")
    return dict(c15_order=o, c15_rich=abs(r / exact_i - 1), c16_none=limit_gap("none", M.NoReaction(), electrode="cell"))


def loose_ladder():
    """The ladder with a scatter as large as a 1 % change of the test gas gives."""
    other = M.AnodeFV(cell, M.SurfaceMechanism(), 80).solve(M.TEST_GAS * np.array([1.01, 1, 1, 1, 1]), 0.5)["i"]
    return dict(c15_roundoff=abs(ladder[-1] - ladder[-2]) / abs(other - ladder[-1]))


def one_route_plain():
    v = [M.AnodeFV(cell, M.SurfaceMechanism("printed"), n).solve(M.TEST_GAS, 0.5)["i"] for n in (40, 80)]
    return dict(c15_rich=abs((v[1] + (v[1] - v[0]) / 3) / exact_i - 1),
                fv_channel=channel_gap(CASES["sticking as printed"]["run"]))


def capped_coverages():
    m = M.SurfaceMechanism(newton_limit=1)
    a = M.AnodeFV(cell, m, 10)
    a.solve(M.TEST_GAS, 0.5)
    return dict(restarts=m.restarts)


def equilibrium_gas():
    inner = M.AnodeFV(cell, M.GlobalReactions(LN_K, 0.1), 20).solve(eq.gas(eq.charge(1.0))[0], 0.5)["c"]
    return dict(c11_max=farthest_approach(lambda x: eq.gas(eq.charge(x))[0])[0],
                c11_inside=float(M.approach(inner, LN_K)[0].max()))


def refit_self():
    _, before, after, run = refit(eq.i_of_x(M.STATIONS), start=(0.0, -0.1))
    return dict(c13_before=before, c13_after=after, c13_ch4=methane_miss(run, eq.gas(eq.q_of_x(M.STATIONS))))


def held_diffusivity(factor):
    """The three-constant refit with its diffusivity factor replaced by ``factor``."""
    c = make_cell(i_h2_scale=fit3[0], i_o2_scale=fit3[1], d_scale=factor)
    run = M.LimitChannel(c, stream, "equilibrium", nodes=6, steps=6)
    p, _, e = M.ratio_peak(run, prof)
    rms = float(np.sqrt(np.mean((run.i_of_x(M.STATIONS) - prof["i"]) ** 2)))
    return dict(c13_three=rms, c13_d=factor, c13_peak3=p, c13_exit3=e, **refitted_ends(factor))


def swapped_diffusivities():
    """The measured points with the two sets of diffusivities exchanged, and the model at 0.52 as the computed 50 % curve."""
    low = {f"r2_{k}": B[f"c13_{k}"] for k in MEASURED_ENDS}
    low["r2_end_low"] = min(low[f"r2_{k}"] - MEASURED_ENDS[k][2] for k in DILUTED)
    c = make_cell(d_scale=fit3[2])
    curve = panel_ratio(lambda v: float(M.limit_anode(c, np.array([[0.5, 0, 0.5, 0, 0]]), v, "none")[0][0]))[0]
    return dict(**measured_misses({k: B[f"r2_{k}"] for k in MEASURED_ENDS}, half_fuller,
                                  {k: B[f"c13_{k}"] for k in MEASURED_ENDS}, half_low), **curve, **low)


def nist_in_own():
    run = M.LimitChannel(cell, stream, "equilibrium", ln_k=LN_K, nodes=6, steps=8)
    p, _, e = M.ratio_peak(run, prof)
    return dict(r4_own_peak=p, r4_own_exit=e)


def two_point():
    order = order_study(wall_points=2)[0]
    return dict(c15_order=order, c15_hit=in_window(order))


def larger_area_shares():
    a, b = half_shares(2.0)
    return dict(r5_share_0=a, r5_share_4=b)


def no_flip_change():
    return dict(flip_peak=area_flip("peak", 1.10), flip_exit=area_flip("exit", 1.04))


def short_channel():
    return dict(**long_efficiencies(20.0), r4_u_none=stream.utilisation(ref["none"].charge(2.0)),
                r4_u_shift=stream.utilisation(ref["shift"].charge(2.0)))


ROWS = [
    ("Eq. 41 with the molar mass of H for H2", lambda: dict(c1_match=eq41_matches(1.00794)[0])),
    ("Table I: A of step 35 read as 1.77e24", lambda: scale_row({35: 1.77 / 1.70})),
    ("Table I: A of step 25 x 1.178", lambda: scale_row({25: 1.178})),
    ("Table I: A of step 5 x 10", lambda: scale_row({5: 10})),
    ("Table I: A of step 10 x 10", lambda: scale_row({10: 10})),
    ("Table I: A of step 9 x 10", lambda: scale_row({9: 10})),
    ("Table I: A of step 7 x 10", lambda: scale_row({7: 10})),
    ("inlet gas as equilibrium of 50 % CH4 and 50 % H2O", lambda: dict(c4_gap=feed_gap(0.5))),
    ("active width 1.0 mm (channel face without the rib)",
     lambda: (lambda c: {**case_claims(c), **with_case(c, "")})(M.channel_case(make_cell, DATA, perimeter=0.10))),
    ("no leakage overpotential (sensitivity)", no_leak_row),
    ("no viscous flow in the anode", lambda: case_claims(M.channel_case(make_cell, DATA, limit=eq, darcy=0.0))),
    ("CO2 adsorption and desorption (steps 9, 10) x 0.1",
     lambda: case_claims(M.channel_case(make_cell, DATA, limit=eq, scale={9: 0.1, 10: 0.1}))),
    ("sticking factor kept in the 'as printed' run", 
     lambda: dict(c7_plain_co=M.channel_case(make_cell, DATA, limit=eq, sticking="corrected")["CO"])),
    ("shift equilibrium only in place of equilibrium", shift_row),
    ("catalyst area x 0.5 (also added to the set of readings)", lambda: area_row(half)),
    ("catalyst area x 2 (also added to the set of readings)", lambda: with_case(twice, "area")),
    ("areas of the two crossings in place of x 2 and x 0.5",
     lambda: dict(as_twice_peak=FLIP[0]["peak"], as_twice_exit=FLIP[0]["exit"],
                  as_half_peak=FLIP[1]["peak"], as_half_exit=FLIP[1]["exit"])),
    ("thresholds 1.10 and 1.04 in the area crossings (sensitivity)", no_flip_change),
    ("drawn equilibrium curve read 3 % high", lambda: drawn_row(1.03)),
    ("drawn equilibrium curve read 3 % low", lambda: drawn_row(0.97)),
    ("drawn charge taken at 2.0 cm", lambda: dict(c9_u=float(stream.utilisation(q_drawn(2.0))))),
    ("printed efficiency 38.0 %", lambda: eff_row(0.380)),
    ("NIST constants in the 'own K' run", nist_in_own),
    ("Q/K evaluated on the equilibrium run", equilibrium_gas),
    ("order taken for H2, control for steps 35/36",
     lambda: dict(c12_order=reaction_order("H2"), c12_control=mech.rate_control(M.TEST_GAS, (35, 36)))),
    ("refit target: the equilibrium curve itself", refit_self),
    ("diffusivity factor 0.7 in place of the refitted one", lambda: held_diffusivity(0.7)),
    ("diffusivity factor 0.85 in both cases",
     lambda: (lambda c: dict(c13_both=c["peak"], c13_both_exit=c["exit"], c13_both_u=c["util"]))(CASES["diffusivities x 0.85"])),
    ("Fuller and refitted diffusivities exchanged in Fig. 4", swapped_diffusivities),
    ("unequal Knudsen coefficients in the 'equal' runs", unequal_knudsen),
    ("no reaction and no viscous flow at the inlet", no_reaction_no_darcy),
    ("diffusivities x 0.85 at the inlet (sensitivity)",
     lambda: dict(c14_base=M.AnodeFV(make_cell(d_scale=0.85), M.SurfaceMechanism(),
                                                                          40).solve(M.FEED, 0.5)["dp"])),
    ("voltage read from the last cell instead of the face", last_cell),
    ("two-point wall gradients", two_point),
    ("last cell instead of the face in the two-point run",
     lambda: dict(c15_two_point=order_study(wall_points=2, electrode="cell")[0])),
    ("ladder scatter of a 1 % change in H2", loose_ladder),
    ("sticking as printed in the finite-volume route only", one_route_plain),
    ("global reactions with k = 1e-5 instead of 0.1 (sensitivity)",
     lambda: dict(c16_fast=limit_gap("equil", M.GlobalReactions(LN_K, 1e-5)))),
    ("Jacobian with 0.9 of the reaction derivative", lambda: dict(jac_err=jacobian_gap(source_slope=0.9))),
    ("coverage Newton stopped after one iteration", capped_coverages),
    ("diffusivities x 1.1 in the H2-H2O cell (sensitivity)", lambda: end_points(1.1)),
    ("twice the catalyst area in the depth shares", larger_area_shares),
    ("shorter channels (2 cm at 0.5 V, 20 cm at 0.8 V)", short_channel),
]
claims.define_rows([label for label, _ in ROWS])
known = {name: opt for name, _, opt in SPEC}
caught = set()
print(f"{'injected defect':<58} {'fails':>5}  value with the defect")
for label, study in ROWS:
    hits = []
    for name, value in study().items():
        if claims.breaks(label, name, float(value) if claims.metrics[name]["kind"] != "exact" else int(value)):
            hits.append(f"{name} {float(value):.4g}")
            caught.add(name)
    print(f"{label:<58} {len(hits):5d}  {'; '.join(hits[:4])}")
open_claims = [k for k, o in known.items() if k not in caught and not o.get("structural")]
print(f"\n{len(ROWS)} rows; {len(caught)} of {len(known)} claims fail under at least one row; "
      f"open: {', '.join(open_claims) or 'none'}")
print("structural, no row moves them:", ", ".join(k for k, o in known.items() if o.get("structural")))
TIMES["break table"] = time.time() - _t
print(f"run time (here {time.time() - T_START:.0f} s: " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %%
# The numbers of the opening paragraph and of Reuse, checked against the claims.
for literal, name in (("1.10", "c8_peak"), ("2.4", "c8_x"), ("1.10", "c9_peak"), ("95 %", "u_low"), ("96 %", "u_high"),
                      ("at most 5.4 %", "c10_high"), ("1.07", "as_twice_peak"), ("1.16", "as_half_peak"), ("73 %", "c8_u")):
    claims.says(literal, name)
assert 0 < B["c10_low"] and B["c10_high"] < 0.054          # "at most" holds after rounding

# %% [markdown]
# **What the page does not say.** That the mechanism is right for this cell: there are no measurements of it, and Fig. 4
# cannot test it. That the paper is wrong: its conclusion holds for the 5 cm channel, and R1 is a property of a printed
# table whose effect on the headline is small. That the authors used the sticking factor: their drawn
# H₂, H₂O, CO₂ and CO curves follow it.
# That equilibrium always gives more current: near the exit its local current density is the lower one, and at 0.8 V the
# order of the totals depends on the constants.
# That a measured current alone would identify the reforming kinetics: a refit of the exchange constants and
# diffusivities can hide the difference in the current; for the paper's model the methane along the channel and the
# computed curves of Fig. 4 still show it; the measured curves of Fig. 4 agree with neither set of diffusivities.
# That a 5 cm cell is typical. Anything about coke or nickel oxide.

# %% [markdown]
# ## What pymrm adds
#
# pymrm supplies the finite-volume anode: `construct_grad` and `construct_div` on `(n, 5)`, with the channel gas and the
# electrolyte-face gas as external boundary values (`shapes_d`), so that nothing is reassembled along the channel;
# `BlockLayout` for the gas, the face and the current in one system; `newton`; and the checks `check_jacobian`,
# `observed_orders` and `find_roots`. The dusty-gas inversion, the surface mechanism with its coverage solver and the
# exact Jacobian are the page's own code, and SciPy marches the channel.
#
# To the paper the page adds the comparison of the current delivered up to each position, the cap from the printed
# efficiency, the two further limits (shift only, no reaction), the equilibrium constants implied by Table I, and the
# origin of the pressure rise. It adds no measurement and no new physics.

# %% [markdown]
# ## Reuse
#
# - **Another feed, voltage or length:** set `model.FEED` to a NumPy array (five fractions that add up to 1, in the
#   order H₂, CH₄, H₂O, CO₂, CO), then `stream = FuelStream(cell)`, `anode = AnodeFV(cell, SurfaceMechanism(), n)` and
#   `KineticChannel(anode, stream, e_cell, length)`. The first solve of an anode can fail, for example at 0.5 V on CH₄
#   and steam alone or on 10 % H₂ in steam. Then first call `anode.solve([0.66, 0.12, 0, 0, 0.22], e_cell=e_cell)`,
#   the paper's feed, on the same object (line 4 below). If it still fails, the voltage may be above the open-circuit
#   voltage of the gas, as for 10 % H₂ in steam at 0.8 V.
#   Before comparing two reforming models, compute the share of the fuel charge that each uses. When both use above
#   about 95 %, the total current cannot tell them apart by more than about 5 %; compare a shorter channel or a higher
#   flow, and measure the methane along the channel as well as the current. With the paper's feed, which
#   is close to equilibrium, the excess at 0.5 V is largest where 73 % of the charge is used, and small in a very short
#   channel. At 0.8 V it is largest where a much smaller share is used, and almost as large near the inlet (line 2
#   below). A steam-rich feed far from equilibrium (10 % H₂, 25 % CH₄, 60 % H₂O, 3 % CO₂, 2 % CO; tried outside the
#   page at 0.5 V) has its largest excess at the inlet. Look at the ratio along the whole channel.
# - **Another mechanism:** `SurfaceMechanism` is written for the 13 surface species of Table I and leaves out steps 3 and 4
#   (the O₂ steps) by number. Another table needs its own `SURFACE`, `REACTIONS`, `LOOPS`, `table_equilibrium` and
#   site density `GAMMA` (set it before building `Cell`, which uses it too), that exclusion changed and the array size
#   13 replaced. Only the CO coverage can change an
#   activation energy. Check the loops and the implied equilibrium constants against
#   thermochemistry first: a table has its own equilibrium.
# - **Dusty gas in another layer:** `Cell.flux` returns fluxes and exact derivatives for five species; page `A4.3` has the
#   same transport in a catalyst pellet with one first-order reaction. Page `D3.1`, the reformer tube, uses one
#   effective diffusivity per species instead.
# - **The limiting cases:** `LimitChannel` gives the equilibrium case without a boundary-value problem, for a feed with
#   carbon; it brings the channel gas to equilibrium first. `limit_anode` does not: a gas that is not at
#   equilibrium gives a wrong current and no error (line 3 below). In the mode `"equilibrium"`, call it with
#   `equilibrate(ELEMENTS @ gas, cell.thermo.ln_k())[0]`. That is the current after the channel gas itself has reached
#   equilibrium. When the channel gas stays as it is, as in a small cell with a high flow, use
#   `AnodeFV(cell, GlobalReactions(cell.thermo.ln_k()), 40).solve(gas, e_cell=e_cell)`; for the gas of line 3 its
#   current is lower. The `"none"` mode of both needs H₂ in the feed; `"shift"` needs CH₄, also CO or CO₂, and also
#   H₂ (or CO with steam, which make it). `LimitChannel` raises an error for other feeds.
#   It also stops when the fuel of the mode is used up well before the exit; take a shorter channel.
# - Related: `J3.1` (Butler-Volmer kinetics), `J3.6` (membrane fuel cell), `A4.5` (diffusivities), `D3.8`
#   (thermochemistry).

# %%
# Parts of the advice above, run once.
used = scaled["stream"].utilisation(scaled["run"].charge(5.0))
print(f"1. feed at 60 cm/s: the kinetic run uses {used:.3f} of the charge in 5 cm; equilibrium delivers "
      f"{scaled['limit'].charge(5.0) / scaled['run'].charge(5.0):.3f} times its current there")
print("2. the paper's feed at 0.8 V, equilibrium over kinetics (current delivered up to each position):")
x_long = np.linspace(0.05, 12.0, 240)
q_long = np.array([float(long_kin.charge(x)) for x in x_long])
for name, label in (("nist", "NIST constants"), ("own", "constants of Table I")):
    ratio = np.array([float(long_eq[name].charge(x)) for x in x_long]) / q_long
    print(f"   {label:<21} largest ratio {ratio.max():.2f}, with {stream.utilisation(q_long[ratio.argmax()]):.2f} of the "
          f"charge used; {ratio[0]:.2f} at {x_long[0]:.2f} cm")
steam_rich = np.array([0.10, 0.25, 0.60, 0.03, 0.02])
as_given, balanced = (float(M.limit_anode(cell, gas, 0.5, "equilibrium")[0][0])
                      for gas in (steam_rich, M.equilibrate(M.ELEMENTS @ steam_rich, LN_K)[0]))
print(f"3. limit_anode in the mode equilibrium, steam-rich feed, 0.5 V: {balanced:.2f} A/cm2 with the gas brought to "
      f"equilibrium first, {as_given:.2f} (wrong) with the gas as it is")
held = M.AnodeFV(cell, M.GlobalReactions(LN_K), 40).solve(steam_rich, e_cell=0.5)["i"]
print(f"   equilibrium in the anode only, the channel gas held as it is: {held:.2f} A/cm2")
bare = [0.0, 0.25, 0.75, 0.0, 0.0]
anode = M.AnodeFV(cell, M.SurfaceMechanism(), 20)
try:
    anode.solve(bare, e_cell=0.5)
    first = "succeeds"
except RuntimeError:
    first = "fails"
anode = M.AnodeFV(cell, M.SurfaceMechanism(), 20)
anode.solve([0.66, 0.12, 0, 0, 0.22], e_cell=0.5)
print(f"4. 25 % CH4 in steam at 0.5 V: a first solve {first}; after one solve on the paper's feed the current is "
      f"{anode.solve(bare, e_cell=0.5)['i']:.2f} A/cm2")
print("5. a table with step 35 read as 1.77e24: largest loop closure "
      f"{scale_row({35: 1.77 / 1.70})['c2_closed']:.3f} instead of {B['c2_closed']:.1e}")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

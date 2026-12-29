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
# title: "Deshmukh et al. (2005): what a staged feed does in a membrane-assisted fluidised bed for methanol oxidation"
# description: "Part of the gas of a bubbling bed enters through membranes. The page solves the two-phase model and asks what the place of the gas and of the oxygen do to the formaldehyde yield at one bubble diameter factor."
# categories: [sec:E, struct:S7, tier:T2, data:tier4]
# date: 2026-12-22
# ---
#
# # Deshmukh et al. (2005): what a staged feed does in a membrane-assisted fluidised bed for methanol oxidation
#
# **Catalog ID:** `E2.10` · **Structures:** `S7` · **Tier:** T2
#
# Deshmukh, Laverman, van Sint Annaland and Kuipers feed part of the gas of a bubbling fluidised bed through
# ceramic membranes and oxidise methanol to formaldehyde in it. They describe conversion and selectivity with
# a one-dimensional two-phase model. This page solves that model, bubbles and emulsion with eight
# species each and gas made by reaction, as one coupled system. It compares the result with the paper's drawn
# curves and measured points (digitised), and asks what the staged feed itself does to the yield, at one
# bubble diameter factor, as a function of the oxygen fraction of the membrane gas. The answer opens the Results.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.29.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "E2.10-deshmukh-membrane-assisted-fluidised-bed"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div, construct_coefficient_matrix, NumJac, newton, checks.find_roots.
import contextlib
import functools
import io
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from scipy import stats
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES, D = time.time(), {}, {}      # D: every number the page claims, by claim name
C, BASE = M.Conditions, M.BASE
KEPT = "distributor kept"                    # the other basis: 9 % O2 held in the distributor gas
sweep_ = functools.lru_cache(maxsize=None)(M.sweep)


def say(text, **values):
    """Show Markdown with computed numbers in it: <<name:format>>."""
    for k, v in values.items():
        while f"<<{k}:" in text:
            a = text.index(f"<<{k}:")
            b = text.index(">>", a)
            text = text[:a] + format(v, text[a + len(k) + 3:b]) + text[b + 2:]
    if "<<" in text:
        raise ValueError(text[text.index("<<"):][:60])
    display(Markdown(text))


def span(lo, hi, digits=1, sign=""):
    """A range, both ends rounded to nearest; ``sign="+"`` prints the signs."""
    return f"{lo:{sign}.{digits}f} to {hi:{sign}.{digits}f}"


# %% [markdown]
# ## Background
#
# Methanol is oxidised to formaldehyde over an iron-molybdate catalyst, and formaldehyde further to carbon
# monoxide. The mixture can explode, which limits the feed. The authors propose to add oxygen along the bed
# through membranes: the local oxygen fraction is then lower and the reactor can run "outside the flammability
# limits" (part 2, p. 5966). **They stage the oxygen for safety and for yield:** they report as shown by experiment that "with
# distributive feeding of oxygen in a MAFBR the overall formaldehyde yield and throughput could be increased" (abstract, p. 5966).
# The bed also stays isothermal.
#
# In a laboratory bed of 5 cm by 5 cm they vary the velocity, the bed height and the part $F$ of the gas that
# enters through the membranes (the permeation fraction, 0 to 50 %). With 40 % through the membranes the
# conversion is higher in low beds; at 0.25 m the effect "becomes negligible" (p. 5971). They name two causes:
# the longer residence time of methanol, because less gas enters below, and smaller bubbles (p. 5970). In
# their model the second cause is the bubble diameter factor $f_{db}$, "the factor with which the bubble diameter as
# calculated with the correlation proposed by Mori and Wen needs to be modified due to the presence of the membranes and gas
# permeation through the membranes" (p. 5972). They fit it to the measured conversions, 0.9 without and 0.8 with 40 %
# permeation, and support it with the residence time tests of part 1, which gave "0.9-1.0 and 0.7-0.8" (p. 5974).
#
# Two things therefore change together between the two fits: where the gas enters, and the factor. This page changes them
# one at a time. **One factor need not be one bubble size:** the printed correlation contains the gas velocity $u_0$. Taken as the local velocity,
# it is lower in the lower part of a staged bed, and so are the bubbles. Part 1 gets the factor from the tests by "Assuming that the bubble growth as a function of height is
# undisturbed by the presence of and the permeation of gas through the membranes, but that simply the average bubble size is
# reduced by a constant factor" (part 1, p. 5961). Read that way, the correlation takes the velocity of the bed without staging.
# That is also how the papers define $u_0$ (below). The page therefore gives the main result with both velocities. It also varies one input that the paper does not print: **the
# oxygen fraction $x_m$ of the gas that goes through the membranes.** The paper calls this gas "air" (pp. 5966,
# 5971), "oxygen and nitrogen" (p. 5967) and "Air/Nitrogen" (Fig. 7, p. 5972).

# %% [markdown]
# ## The published model
#
# The bubble phase is a series of $N_b = 20$ stirred tanks, the emulsion a series of $N_e = 5$ (p. 5972).
# Reaction takes place in the emulsion. Part 2, Table 3 (p. 5971) gives the balances for compartment $n$. Here they are divided by the
# cross section $A_T$, and $C_{p,i}$ denotes the assumed uniform permeate composition:
#
# $$u^s_{b,n-1}C_{b,n-1,i}-u^s_{b,n}C_{b,n,i}+\frac{u_{tot}F\,C_{p,i}\,\delta_{b,n}}{N_b}+\chi_n C_{e,n,i}
#   -\frac{K_{be,n}V_{b,n}}{A_T}(C_{b,n,i}-C_{e,n,i})=0$$
#
# $$u^s_{e,n-1}C_{e,n-1,i}-u^s_{e,n}C_{e,n,i}+\frac{u_{tot}F\,C_{p,i}(1-\delta_{b,n})}{N_b}-\chi_n C_{e,n,i}
#   +\frac{K_{be,n}V_{b,n}}{A_T}(C_{b,n,i}-C_{e,n,i})+\sum_j\nu_{ij}R_j\frac{m_{cat}}{A_T}=0$$
#
# with the gas that the emulsion hands to the bubbles
#
# $$\chi_n=(u^s_{e,n-1}-u^s_{e,n})+\frac{u_{tot}F(1-\delta_{b,n})}{N_b}+\sum_j\Big(\sum_i\nu_{ij}\Big)R_j\frac{m_{cat}RT}{P A_T}.$$
#
# The inlet flows are $u^s_{b,0}=(1-F)u_{tot}\delta_{b,0}$ and $u^s_{e,0}=(1-F)u_{tot}(1-\delta_{b,0})$. The
# last term of $\chi_n$ is the gas made by reaction.
#
# **Kinetics** (part 2, Tables 4 and 5, pp. 5971-5972; the paper takes them from Deshmukh's thesis, Twente 2004,
# which this page has not consulted). With $P$ in atm:
#
# $$R_{HCHO}=k_{HCHO}\,\theta_M\,\theta_O,\qquad R_{CO}=k_{CO}\,\theta_F\,\theta_O,\qquad
#   R_{DME\to HCHO}=k_{DME-HCHO}\,\theta_D\,\theta_O$$
#
# $$\theta_M=\frac{K_MP_M}{1+K_MP_M+K_WP_W},\quad \theta_F=\frac{P_F}{1+K_MP_M+K_WP_W},\quad
#   \theta_O=\frac{K_OP_O^{1/2}}{1+K_OP_O^{1/2}},\quad \theta_D=\frac{K_DP_D}{1+K_DP_D}$$
#
# $$R_{DME}=k_{DME}\Big(P_M-\frac{P_DP_W}{K^{eq}_{DME}P_M}\Big),\qquad
#   R_{DMM}=k_{DMM}\Big(P_FP_M-\frac{P_{DMM}P_W}{K^{eq}_{DMM}P_M}\Big)$$
#
# DME is dimethyl ether and DMM dimethoxymethane. Methyl formate is in the reaction scheme (Table 1) but has no
# rate.
#
# **Closures** (part 1, Table 2, p. 5962, and Eq. 1, p. 5961). The bubble diameter is
# $d_b=f_{db}[d_{b,max}-(d_{b,max}-d_{b0})e^{-0.3z/D_T}]$ with $d_{b,max}=D_T$ and $d_{b0}=0.376(u_0-u_{mf})^2$. The
# visible bubble flow follows $(u^s_{b,max}-u^s_b)/(u^s_{b,max}-u^s_{b,0})=e^{-0.55z/(H_{mf}D_T)}$ with
# $u^s_{b,max}=u_0-u_{mf}$. Further $u_b=u_0-u_{mf}+0.711\sqrt{gd_b}$, $\delta_b=u^s_b/u_b$, the exchange coefficient
# $1/K_{be}=1/K_{bc}+1/K_{ce}$ with the usual two resistances, and the expanded height $H_f$ from $C_1$ and $C_2$.
#
# | Symbol | Meaning | In the code |
# |---|---|---|
# | $F$, $f_{db}$, $x_m$ | staged part of the gas, bubble diameter factor, O2 fraction of the membrane gas | `F`, `f`, `xm` |
# | $H_{mf}$ | packed height | `H` |
# | $u/u_{mf}$ at room temperature | 6, 8 or 10 in the experiments | `N` |
# | $u_{tot}$ | total superficial velocity at 275 °C | `u_tot` |
# | $\chi$ | gas handed from the emulsion to the bubbles | last unknown of `Bed` |
# | $X$, $Y$, $S_i$ | methanol conversion, formaldehyde yield, selectivity on carbon | `X`, `Y`, `SF`, `SCO`, `SD` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** $D_T$ = 0.05 m; particles of 75-150 µm and 1750 kg/m³ (part 1, p. 5956); about 400 g of catalyst for
# 0.15 m of packed bed (part 2, p. 5967); 275 °C, 17 % CH3OH and 9 % O2 overall, 6, 8 and 10 $u_{mf}$ at room temperature
# (Figs. 5 to 11); $f_{db}$ 0.9, 0.9 and 0.8 at $F$ = 0, 0.2 and 0.4 (Fig. 11).
#
# **CHOSEN by the page, because the paper does not print them:**
#
# - gas viscosity, 2.74e-5 Pa s, a value without a source; the main result is repeated at 0.9 and 1.1 times it;
# - diffusivity of CH3OH in N2, 4.84e-5 m²/s, without a source; the method and the diffusion volumes of Fuller, Schettler and Giddings
#   (1966), Table I, which page `A4.5` holds, give the value printed below, and the main result is repeated with it;
# - density of the ideal gas; $d_p$ = 112.5 µm, the middle of the sieve range; $P$ = 1 atm
#   ("near atmospheric", p. 5967);
# - $u_{tot}$ per unit $u/u_{mf}$, inferred from the time axis of Fig. 10 (below);
# - **$x_m$: varied from nitrogen (0) to air (0.21), and not assigned to the paper;**
# - closures evaluated at the centre of each compartment; the baseline uses the local gas velocity in them (below); $H_f$ at the mean
#   velocity $u_{tot}(1-F/2)$ in both main cases; catalyst spread evenly; if $\chi<0$ the bubbles hand gas to the emulsion;
# - DME + O2 → 2 HCHO + H2O for $R_{DME\to HCHO}$, whose stoichiometry is not printed; selectivities on carbon;
# - nine conditions for the main result: packed heights 0.15, 0.20 and 0.25 m at 6, 8 and 10 $u_{mf}$ (the paper's
#   Fig. 5 has eight of them), and $f_{db}$ = 0.9;
# - all thresholds of the verdicts.
#
# **Printed steps that can be read in more than one way.** The exponents $0.55z/(H_{mf}D_T)$ and $0.275/D_T$ are not
# dimensionless; the inlet bubble flow has one formula in part 2 (Table 3) and another in part 1 (Table 2); $d_{b0}$ can exceed
# $D_T$. The baseline takes these formulas as printed, in SI units.
#
# **The velocity in the closures.** The closures use $u_0$, which part 1 defines as the "superficial gas velocity to the reactor"
# (notation, p. 5964). In staged beds too the authors use the symbol for the overall velocity (part 2, Fig. 11c, 40 % permeation, p. 5974). In the bubble
# flow formula that velocity would give more bubble gas than there is gas low in a staged bed (checked at 0.20 m, 10 $u_{mf}$, 40 %
# staged), so the page uses the local gas velocity there. The baseline uses the local velocity in all closures, which is the
# page's choice. Neither part says which velocity the calculations for staged beds used: Table 2 also prints $u^s_e=u_0-u^s_b$, and with the inlet flows of Table 3, $(1-F)u_{tot}$ together, that holds in a staged bed only if $u_0$ is the local velocity. The second main case has the overall velocity in the diameter and rise formulas. Numbers without a remark on the velocity are for the local one.
#
# The main result is repeated under sixteen readings, which include changes of $D_g$, $d_p$ and $u$.

# %%
T_K = 548.15
VOL = load_data("fuller-1966-table1-diffusion-volumes.csv", page="A4.5-fuller-schettler-giddings").set_index("entry").diffusion_volume


def k_dg(T=T_K):
    """CH3OH in N2 at 1 atm by Fuller, Schettler and Giddings (1966), Eq. 4 with their Table I, m2/s."""
    v_m, v_n2 = VOL["C"] + 4 * VOL["H"] + VOL["O"], VOL["N2"]
    return dict(dg_fuller=1e-4 * 1.00e-3 * T**1.75 * np.sqrt(1 / 32.04 + 1 / 28.01) / (v_m ** (1 / 3) + v_n2 ** (1 / 3)) ** 2)


D.update(k_dg())
rho = 101325.0 * (0.17 * 32.04 + 0.09 * 32.0 + 0.74 * 28.01) * 1e-3 / (M.GAS_R * T_K)
print(f"diffusivity by the 1966 table {D['dg_fuller']:.3g} m2/s (used {BASE.D_g:.3g}); density {rho:.4f} kg/m3 (used {BASE.rho_g:.3g}); viscosity used {BASE.mu:.3g} Pa s")
print("constants at 275 C:", ", ".join(f"{k} {v:.4g}" for k, v in M.constants().items()))


def k_order(T=T_K):
    return dict(o2_order_9=float(M.oxygen_order(0.09, T)), o2_order_2=float(M.oxygen_order(0.02, T)))


SIEVE = (75e-6, 112.5e-6, 150e-6)


def k_umf(mu=BASE.mu, sizes=SIEVE):
    """10 u_mf (room) in units of u_mf at 548 K: by the correlation at both temperatures, and with the inferred velocity."""
    a, b = np.array([M.velocity_ratio(d, mu) for d in sizes]).T
    return dict(c17_corr=a[1], c17_corr_spread=np.ptp(a), c17_sieve_min=b.min(), c17_sieve_max=b.max())


D.update(k_order())
D.update(k_umf())
say("The printed law has a local order in oxygen of <<a:.2f>> at 9 % O2 and <<b:.2f>> at 2 % (the paper: \"almost zero order under the reaction conditions investigated\", p. 5973).",
    a=D["o2_order_9"], b=D["o2_order_2"])
say("**Velocity.** The paper equates 10 $u_{mf}$ at room temperature with 18 $u_{mf}$ at reactor temperature (p. 5967). The ratio 1.8 is close to the gas expansion factor alone "
    "(<<e:.2f>> from 20 to 275 °C), which would leave $u_{mf}$ unchanged. With the printed correlation and the chosen gas properties at both temperatures, 10 $u_{mf}$ at room temperature "
    "is <<r:.1f>> $u_{mf}$ at 275 °C, with a spread of <<d:.2f>> across the three particle sizes tested. The velocity that the page infers from Fig. 10 is <<a:.0f>> to <<b:.0f>> times the hot $u_{mf}$ for particles of 150 to 75 µm, so that multiple rests on the CHOSEN size.",
    e=T_K / 293.15, r=D["c17_corr"], d=D["c17_corr_spread"], a=D["c17_sieve_min"], b=D["c17_sieve_max"])

# %% [markdown]
# ## The data
#
# Table 2 of part 2 is the paper's only table of results; it is typed in `model.py`. The other results exist as
# figures. Figs. 5, 8, 9, 10 and 11 were digitised from the native 600 dpi images in the PDF: the model curves of
# Figs. 8 to 11 and the measured points of Figs. 5 and 11. **Every comparison with a figure below rests on these DIGITISED points.** The reading errors
# are in the sidecars (0.1 to 0.2 points of conversion for free symbols, up to 0.5 where symbols overlap in Fig. 5).
#
# The time axis of Fig. 10 has no printed definition and its model curves have no printed bed height. The model markers of Fig. 10a lie close to
# $\tau N$ = 12.955 s for $N$ = 6 to 100 (range printed below), which is $H/u$ for $H$ = 0.25 m and $u$ = 0.0193 m/s per unit $N$.
# Both numbers are inferred. The page uses this velocity as its baseline at 275 °C. The caption of Fig. 10 (p. 5973) gives 10 to 20 $u_{mf}$ at room
# temperature, which does not agree with the 6 to 100 that the page reads from the markers.
#
# **The velocity does not agree with Fig. 1 either.** That figure (p. 5968) prints at most 6 L/min for the three controllers of the distributor gas, methanol
# vapour not counted, and 7.5 L/min at the after burner. The inferred velocity is a larger flow (printed below). The page does not resolve this. It repeats
# the main result at 7.5 L/min.

# %%
FILES = dict(fig5="deshmukh2005-fig5-measured.csv", fig8="deshmukh2005-fig8-model.csv", fig9="deshmukh2005-fig9-model.csv",
             fig10="deshmukh2005-fig10-model.csv", fig11="deshmukh2005-fig11-model.csv", fig11m="deshmukh2005-fig11-measured.csv")
DATA = {k: load_data(v, page=PAGE) for k, v in FILES.items()}
print(cite_data(load_meta(FILES["fig10"], page=PAGE)))
print({k: len(v) for k, v in DATA.items()}, "rows;", "tau N in Fig. 10a:",
      "{:.3f} to {:.3f} s".format(*np.percentile((lambda d: d.tau_s * d.u_over_umf_room)(DATA["fig10"][DATA["fig10"].F == 0]), [0, 100])))


def k_table2(S_row6=91.42, Y_row6=85.41, first=0, among_others=False):
    t, q = M.TABLE2[first:], M.table2_closure(S_row6, Y_row6)
    fit = stats.linregress(t[:, 3], t[:, 6])
    return dict(c15_row6=abs(q["row6"]), c15_others=max(q["others"], abs(q["row6"]) if among_others else 0.0),
                t2_S_from_Y=q["S_from_Y"], t2_r=fit.rvalue, t2_spread=np.ptp(t[:, 3]))


def k_t2_below(H=0.25, N=8):
    """Unstaged yield of Fig. 5 (DIGITISED) at height ``H`` and ``N`` u_mf, minus the yields of Table 2 (20 % staged), points."""
    f5 = DATA["fig5"]
    y0 = f5[(f5.F == 0) & np.isclose(f5.H_packed_m, H) & (f5.u_over_umf_room == N)].Y_HCHO_pct.item()
    d = y0 - M.TABLE2[:, 5]
    return dict(t2_below_min=d.min(), t2_below_max=d.max(), t2_below_uneven=d[1:].min())   # row 0: 33/33/33


D.update(k_table2())
D.update(k_t2_below())
say("**Table 2, seven splits of the membrane gas over three bundles (printed).** Selectivity times conversion gives the yield within <<o:.4f>> points in six rows. In the row 40/40/20 it misses by "
    "<<a:.2f>> points; a selectivity of <<s:.2f>> instead of the printed 91.42 repairs the row and also brings its sum of selectivities below 100 %. CO selectivity and conversion are positively correlated "
    "across the seven tested splits (r = <<r:.3f>>).", o=D["c15_others"], a=D["c15_row6"], s=D["t2_S_from_Y"], r=D["t2_r"])

# %% [markdown]
# ## PyMRM implementation
#
# **Unknowns.** Per cell: the eight component flows of the bubble gas, the eight of the emulsion gas, both over
# $u_{tot}C_{tot}$, and $\chi$. Velocities are then sums of unknowns, and convection has the constant velocity 1. Its
# operator (`construct_convflux_upwind`, `construct_div`) is built once; the inlet flows enter through `shapes_d`.
#
# **Tanks.** First-order upwind on $n$ cells with the outlet `{"outflow": True}` is a cascade of $n$ stirred tanks, so 20
# cells are the paper's 20 compartments. For $N_e=5$ the component balances of four emulsion cells are added, and
# their mole fractions are set equal; the volume flows stay per compartment.
#
# **All conditions at once.** The shape is $(n, K, 17)$: $K$ operating conditions share one Newton system. The cases do not
# interact, and `NumJac` needs the same 17 perturbations for one case as for a hundred. This makes the
# sweeps below cheap.
#
# **The Jacobian step.** `NumJac` perturbs unknowns below 1 by an absolute step. The rate contains $\sqrt{P_{O_2}}$, and oxygen can
# fall to $10^{-4}$ and below in the emulsion, so the step is set to $10^{-7}$. If a solve fails because oxygen is nearly used up, it is repeated
# with a step of $10^{-9}$, following the oxygen consumption up from zero (counted below). The coupled bed checks Newton success, $0<X<1$,
# nonnegative outlet O2 and $H_f>H_{mf}$. It also checks the carbon and oxygen balances in standard runs.

# %%
_c = C(0.20, 10, [0.0, 0.4], [0.9, 0.8])
_bed = M.Bed(20, 5, 2)
_fun, _inlet, _h = _bed.problem(_c)
_j = check_jacobian(_fun, _bed.guess(_inlet), rtol=1e-3)
Q = _bed.solve(_c)
print(f"Newton iterations (here {Q['nit']})")
print(f"Jacobian against central differences at the initial guess: ok = {_j['ok']}")
for i, lab in enumerate(("F 0,   f 0.9", "F 0.4, f 0.8")):
    print(f"{lab}: X {100 * Q['X'][i]:.2f} %, Y {100 * Q['Y'][i]:.2f} %, S_CO {100 * Q['SCO'][i]:.2f} %, S_DME {100 * Q['SD'][i]:.2f} %, H_f {Q['H_f'][i]:.3f} m")
assert _j["ok"]

# %% [markdown]
# ### Check table
#
# Before the Results section, the page's functions must reproduce a table of values computed by another script (numpy and
# scipy, no pymrm, no code of this page). The rows of the tanks were marched tank by tank there; the rows named `plug`
# and `pfr` come from an initial-value solver. The rows from Table 2 and Fig. 10 use the same arithmetic as the page and
# guard the transcription.

# %%
_t = time.time()


def fig10_split(f_curves=0.8, step=(0.9, 0.8)):
    """Staging at one factor and the factor step, read from the drawn curves of Fig. 10 (DIGITISED), points."""
    d = DATA["fig10"][DATA["fig10"].f_db != "PFR"].assign(f=lambda t: t.f_db.astype(float))

    def x(F, f, N):
        return 100 * float(d[(d.F == F) & np.isclose(d.f, f) & (d.u_over_umf_room == N)].X.iloc[0])
    return {N: (x(0.4, f_curves, N) - x(0.0, f_curves, N), x(0.0, step[1], N) - x(0.0, step[0], N)) for N in (10, 8, 6)}


SWEEP = {M.LOCAL: M.sweep()}
FIVE = [(0.15, 10), (0.20, 10), (0.25, 10), (0.25, 8), (0.25, 6)]
CROSS = M.crossings()
FIT = M.fit_drawn(DATA["fig10"], DATA["fig5"])
PFR = M.pfr_match(DATA["fig10"])
PFR_NW = M.pfr_match(DATA["fig10"], (("KW", 0.0),))
REFIT = {}
A0 = M.Refit(DATA["fig5"], 0.0)
REFIT["baseline"] = dict(f0=A0.best(), step={v: M.refit_step(A0, M.Refit(DATA["fig5"], 0.4, x_m=v)) for v in (0.075, 0.09, 0.15, 0.21)})
SPLITS = {v: M.bundle_splits(x_m=v) for v in (0.09, 0.21)}


def check_rows():
    """The quantities of the check table, by row name."""
    c = {f"kin_{k}": v for k, v in M.constants().items()}
    h = M.Hydrodynamics(C(0.20, 10, 0.0, 0.9), BASE)
    cold = M.Hydrodynamics(C(0.20, 10, 0.0, 0.9), replace(BASE, mu=1.76e-5, rho_g=1.206))
    c.update(Ar=h.Ar, umf_548K=h.u_mf, eps_mf=h.eps_mf, Hf_test=h.H_f[0], ub0_test=h.us_b0[0], umf_293K=cold.u_mf,
             u_per_umf_fig10=0.25 / 12.955, umf_293K_from_fig10=0.25 / 12.955 * 293.15 / 548.15, u_over_umf_hot_at_10=h.u_tot[0] / h.u_mf)
    for z in (0.05, 0.2):
        for n, v in zip(("db", "ub", "delta", "Kbe", "ubs"), h.local(z, np.array([0.193]))):
            c[f"{n}_z{z}"] = v[0]
    q = M.solve(C([0.2, 0.2, 0.2, 0.15, 0.25], [10, 10, 10, 6, 50], [0, 0.4, 0.2, 0.4, 0], [0.9, 0.8, 0.9, 0.8, 1.0]))
    for i, lab in enumerate(("F0", "F40", "F20", "H15N6", "H25N50")):
        for k, n in (("X", "X"), ("SF", "SF"), ("SCO", "SCO"), ("SD", "SD"), ("Y", "Y"), ("O2", "O2"), ("grow", "grow"), ("H_f", "Hf")):
            c[f"{lab}_{n}"] = q[k][i]
    for lab, a in (("F0", (0.2, 10, 0.0, 0.9)), ("F40", (0.2, 10, 0.4, 0.8))):
        p = M.plug_flow(C(*a))
        c.update({f"plug_{lab}_{k}": p[k][0] for k in ("X", "SF", "SCO", "SD")})
    c.update({f"X_Ne{n}_f1": M.solve(C(0.2, 10, 0.0, 1.0), n_e=n)["X"][0] for n in (1, 2, 5, 10, 20)})
    w = M.damkohler(C(0.25, [100, 50, 10]), BASE, BASE.u_unit * np.array([100.0, 50.0, 10.0]))
    c.update({f"pfr_X_N{n}": x for n, x in zip((100, 50, 10), M.homogeneous_pfr(w))})
    c.update(pfr_scale_printed=PFR[0], pfr_rms_printed=PFR[1], pfr_scale_no_water=PFR_NW[0], pfr_rms_no_water=PFR_NW[1])
    s = SWEEP[M.LOCAL]
    for j, v in enumerate(M.X_M):
        c.update({f"xm{v:g}_{k}": s[k][1][M.TEST, j] for k in ("X", "Y", "SCO", "SD")})
    g = M.headline(s)
    c.update(gain_Y_nitrogen_min=g["n2_min"], gain_Y_nitrogen_max=g["n2_max"], gain_Y_air_min=g["air_min"], gain_Y_air_max=g["air_max"],
             gain_Y_uniform_min=g["uni_min"], gain_Y_uniform_max=g["uni_max"], max_step_Y_in_xm=g["step_max"],
             xm_break_even_test=CROSS[M.TEST], xm_break_even_min=CROSS.min(), xm_break_even_max=CROSS.max())
    st = M.factor_steps(pairs=FIVE)["X"]
    for i, (H, N) in enumerate(FIVE):
        lab = f"H{100 * H:.0f}N{N}"
        c.update({f"staging_f0.8_{lab}": st["staged_08"][i], f"staging_f0.9_{lab}": st["staged_09"][i], f"factor_step_{lab}": st["step"][i]})
    a8, a1 = fig10_split(), fig10_split(1.0)
    d = DATA["fig10"][DATA["fig10"].f_db != "PFR"].assign(f=lambda t: t.f_db.astype(float)).set_index(["F", "f", "u_over_umf_room"]).X
    for N in (10, 8, 6):
        c.update({f"fig10_staging_f0.8_N{N}": a8[N][0], f"fig10_factor_step_N{N}": a8[N][1], f"fig10_staging_f1_N{N}": a1[N][0],
                  f"fig10_staging_f0.9_N{N}": 100 * ((d[0.4, 0.8, N] + d[0.4, 1.0, N]) / 2 - d[0.0, 0.9, N])})
    c.update(fig10_f_F0=FIT["ls", 0.0], fig10_f_F40=FIT["ls", 0.4], fig10_paired_step=FIT["step"], fig10_paired_se=FIT["se"])
    b = REFIT["baseline"]
    c.update(refit_f_F0=b["f0"][0], refit_rms_F0=b["f0"][1])
    for v, (x, se) in b["step"].items():
        c.update({f"refit_step_xm{v:g}": x, f"refit_step_se_xm{v:g}": se})
    t, fit = M.table2_closure(), stats.linregress(M.TABLE2[:, 3], M.TABLE2[:, 6])
    c.update(T2_row6_SC_minus_Y=t["row6"], T2_row6_S_from_Y=t["S_from_Y"], T2_other_rows_max=t["others"], T2_slope=fit.slope, T2_r=fit.rvalue, T2_spread_X=np.ptp(M.TABLE2[:, 3]))
    for v in (0.09, 0.21):
        c.update({f"T2_model_X_row1_xm{v:g}": SPLITS[v][0], f"T2_model_spread_xm{v:g}": np.ptp(SPLITS[v])})
    c["gain_Y_air_max_xO0.19"] = M.headline(M.sweep(xO=0.19))["air_max"]
    return {k: float(v) for k, v in c.items()}


CHECK = check_rows()
with contextlib.redirect_stdout(io.StringIO()) as _out:       # its worst deviation is a tolerance effect
    assert_check_values(CHECK, page=PAGE)
print(f"(here {_out.getvalue().strip()})")
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(_tab)} check rows agree within their tolerance; {sum(n.startswith(('plug', 'pfr')) for n in _tab.name)} of them come from an initial-value solver")
TIMES["check table"] = time.time() - _t

# %% [markdown]
# ## Results

# %%
_t = time.time()


def k_head(r=BASE, **kw):
    """Main result at the nine conditions, and the selectivities at the test condition."""
    s = SWEEP[M.LOCAL] if r is BASE and not kw else sweep_(r, **kw)
    g = M.headline(s)
    return dict(c4_n2_min=g["n2_min"], gain_n2_max=g["n2_max"], gain_uniform_min=g["uni_min"], gain_uniform_max=g["uni_max"],
                gain_air_min=g["air_min"], c5_air_max=g["air_max"], c6_step_max=g["step_max"], gain_n2_test=s["dY"][M.TEST, 0],
                gain_air_test=s["dY"][M.TEST, -1],
                c8_co_change=100 * abs(s["SCO"][1][M.TEST, 4] - s["SCO"][1][M.TEST, 2]), c8_dme_rise=100 * (s["SD"][1][M.TEST, 4] - s["SD"][1][M.TEST, 2]))


def k_cross(**kw):
    """Where the yield equals that of the unstaged feed: one root per condition."""
    x = CROSS if not kw else M.crossings(**kw)
    edge = np.minimum(x - 0.03, 0.12 - x)
    return dict(c7_inside=int((edge > 0).sum()), c7_margin=float(np.abs(edge).min()), xm_even_min=x.min(), xm_even_max=x.max(), xm_even_test=x[M.TEST])


NO_DME = replace(BASE, factors=(("k3", 0.0),))
NO_ORDER = replace(BASE, oxygen="no order")
NO_USE = replace(BASE, oxygen_use=0.0)
CAUSE = {}


def k_cause(feed="fixed totals", use=0.0, keep=False):
    """What stays of the gain or loss with air when one candidate cause is removed."""
    air = {}
    for lab, r in (("printed", BASE), ("no DME", NO_DME), ("no order", NO_ORDER), ("no use", replace(BASE, oxygen_use=use))):
        s = M.sweep(r, x_m=(0.21,), feed=feed)
        air[lab] = s["dY"]
        if keep:
            CAUSE[lab] = s
    p = air["printed"][:, 0]
    overall = M.sweep(replace(R_TOT, oxygen_use=use), x_m=(0.21,), feed=feed)["dY"]
    return dict(cause_no_use_utot_min=overall.min(), cause_no_use_utot_max=overall.max(), cause_no_dme_min=(air["no DME"][:, 0] / p).min(), cause_no_dme_max=(air["no DME"][:, 0] / p).max(),
                cause_no_order_min=(air["no order"][:, 0] / p).min(), cause_no_order_max=(air["no order"][:, 0] / p).max(),
                cause_no_use_min=air["no use"][:, 0].min(), cause_no_use_max=air["no use"][:, 0].max())


def k_profile(feed="fixed totals", second=0.0):
    """Oxygen in the emulsion gas at the test condition, in percent; first and last emulsion tank."""
    q = M.solve(C(0.20, 10, [0.0, 0.4, 0.4], 0.9, [0.09, second, 0.21], feed=feed))
    e = q["U"][:, :, 8:16]
    x = 100 * e / e.sum(-1, keepdims=True)
    if feed == "fixed totals":
        PROFILE.update(q=q, x=x)
    return dict(o2_first_unstaged=x[0, 0, M.O], o2_first_air=x[0, 2, M.O], ch3oh_first_air=x[0, 2, M.M], o2_last_air=x[-1, 2, M.O])


PROFILE = {}


def k_steps(r=BASE):
    """The step f 0.9 to 0.8 without staging."""
    s = M.factor_steps(r)
    return dict(step_X_min=s["X"]["step"].min(), step_X_max=s["X"]["step"].max(), step_Y_min=s["Y"]["step"].min(), step_Y_max=s["Y"]["step"].max())


def k_feed(F=0.4):
    share, o2, _ = M.feed_split(F, x_m=(0.09, 0.15, 0.21) if F < 0.42 else (0.05, 0.09, 0.15))
    n2 = M.feed_split(F, x_m=(0.0,))
    return dict(feed_share_air=100 * share[2], feed_o2_air=100 * o2[2], feed_share_uniform=100 * share[0], feed_share_15=100 * share[1],
                feed_o2_n2=100 * n2[1][0], feed_ch3oh_n2=100 * n2[2])


R_TOT = M.READINGS[M.OVERALL]
R_DB = replace(BASE, velocity="d_b total")
X3 = (0.0, 0.09, 0.21)
SIZES, PROPS, TANKS = {}, {}, {}


def ends(tag, d):
    """Smallest and largest of nine conditions for staged nitrogen, 9 % O2 and air."""
    return {f"{tag}_{n}_{e}": getattr(d[:, j], e)() for j, n in enumerate(("n2", "uniform", "air")) for e in ("min", "max")}


def k_75(feed="fixed totals"):
    """Membrane gas with 7.5 % O2, with the local and with the overall velocity."""
    d, e = (M.sweep(r, x_m=(0.075,), feed=feed)["dY"] for r in (BASE, R_TOT))
    return dict(gain_75_min=d.min(), gain_75_max=d.max(), utot_75_min=e.min(), utot_75_max=e.max())


def k_basis(feed=KEPT):
    """9 % O2 kept in the distributor gas, against the same unstaged feed; the total oxygen varies."""
    g, t = M.headline(sweep_(feed=feed)), M.sweep(R_TOT, x_m=(0.21,), feed=feed)["dY"]
    return dict(basis_n2_min=g["n2_min"], basis_n2_max=g["n2_max"], basis_air_min=g["air_min"], basis_air_max=g["air_max"],
                basis_air_utot_min=t.min(), basis_air_utot_max=t.max())


def k_sizes(f_staged=None):
    """The main result with the overall velocity in the diameter formula alone, and in the diameter and rise-velocity formulas."""
    d = {n: M.sweep(r, x_m=X3, f_staged=f_staged)["dY"] for n, r in (("local", BASE), ("db", R_DB), ("utot", R_TOT))}
    if f_staged is None:
        SIZES.update(d)
    gone = np.array([1 - d[n][:, 0] / d["local"][:, 0] for n in ("db", "utot")])       # part of the nitrogen gain that disappears
    e = {**ends("db", d["db"]), **ends("utot", d["utot"])}
    e["split_utot_total_min"], e["split_utot_total_max"] = e.pop("utot_n2_min"), e.pop("utot_n2_max")
    return dict(e, n2_bubble_part_min=gone.min(), n2_bubble_part_max=gone.max())


def k_ratio(r=BASE):
    ratio, first = M.mean_bubble_ratio(r)
    return dict(db_ratio_n2=ratio, db_first_unstaged=1e3 * first[0], db_first_n2=1e3 * first[1])


def k_cross_utot(r=R_TOT):
    x = CROSS if r is BASE else M.crossings(r)
    return dict(xm_even_utot_min=x.min(), xm_even_utot_max=x.max())


def k_props(f_staged=None):
    """The main result with the 1966 table's diffusivity, and at 0.9 and 1.1 times the viscosity."""
    runs = {"dg": replace(BASE, D_g=D["dg_fuller"]), "mu 0.9": replace(BASE, mu=0.9 * BASE.mu), "mu 1.1": replace(BASE, mu=1.1 * BASE.mu)}
    d = {n: M.sweep(r, x_m=X3, f_staged=f_staged)["dY"] for n, r in runs.items()}
    if f_staged is None:
        PROPS.update(d)
    e = {**ends("dg", d["dg"]), **ends("mu", np.concatenate([d["mu 0.9"], d["mu 1.1"]]))}
    return {k: v for k, v in e.items() if "uniform" not in k}


def k_tanks(feed="fixed totals"):
    """Air staged at the test condition with 1 to 20 emulsion tanks: change of the yield, and O2 in the first tank."""
    out = {}
    for n in (1, 2, 4, 5, 10, 20):
        s = M.sweep(x_m=(0.21,), pairs=[M.NINE[M.TEST]], feed=feed, n_e=n)
        e = s["U"][0, 1, 8:16]
        out[n] = float(s["dY"][0, 0]), float(100 * e[M.O] / e.sum())
    if feed == "fixed totals":
        TANKS.update(out)
    more = [out[n][0] for n in out if n > 1]
    return dict(tanks_air_one=out[1][0], tanks_air_min=min(more), tanks_air_max=max(more), o2_first_air_20=out[20][1])


FOUR = {"baseline": M.LOCAL, "z/D_T": "exp(-0.55 z/D_T)", "u_br0 delta_b0": "u_b0 = u_br0 delta_b0 (part 1)", "u_tot": M.OVERALL}
for lab, name in list(FOUR.items())[1:]:
    _a = M.Refit(DATA["fig5"], 0.0, M.READINGS[name])
    REFIT[lab] = dict(f0=_a.best(), step={v: M.refit_step(_a, M.Refit(DATA["fig5"], 0.4, M.READINGS[name], v)) for v in (0.09, 0.21)})
LOW = {v: M.refit_step(A0, M.Refit(DATA["fig5"], 0.4, x_m=v)) for v in (0.0, 0.05)}        # baseline, less oxygen in the membrane gas
_a = M.Refit(DATA["fig5"], 0.0, R_TOT)
LOW_TOT = {v: M.refit_step(_a, M.Refit(DATA["fig5"], 0.4, R_TOT, v)) for v in LOW}         # the same with the overall velocity


def k_refit(rich=0.21, readings=REFIT, use="baseline", low=LOW, low_tot=LOW_TOT, nine=0.09):
    b, at9 = readings[use], [v["step"][nine][0] for v in readings.values()]
    return dict(c11_worst=max(v["step"][rich][0] - v["step"][0.09][0] for v in readings.values()), refit_f0=b["f0"][0], refit_step_9=b["step"][0.09][0], refit_step_21=b["step"][0.21][0],
                refit_step_n2=low[0.0][0], refit_step_5=low[0.05][0], refit_step_utot_n2=low_tot[0.0][0], refit_step_utot_5=low_tot[0.05][0],
                refit_step_9_min=min(at9), refit_step_9_max=max(at9))



def k_f20(N=10, F=0.2):
    """20 % staged at 10 u_mf (Fig. 11b) minus not staged (Fig. 5) at 0.15, 0.20 and 0.25 m, points (DIGITISED)."""
    f5, m = DATA["fig5"], DATA["fig11m"]
    out = {}
    for H in (0.15, 0.20, 0.25):
        x, s = (m[np.isclose(m.F, F) & np.isclose(m.H_packed_m, H) & (m.quantity == q)].value_pct.item() for q in ("X", "S_HCHO"))
        y0 = f5[(f5.F == 0) & np.isclose(f5.H_packed_m, H) & (f5.u_over_umf_room == N)].Y_HCHO_pct.item()
        out[f"f20_dY_{100 * H:.0f}"] = x * s / 100 - y0
    return out


def k_measured(column="Y_HCHO_pct"):
    """Fig. 5 (DIGITISED): 40 % staged minus not staged at equal height and velocity, points."""
    t = DATA["fig5"].pivot(index=["H_packed_m", "u_over_umf_room"], columns="F", values=column).dropna()
    d = t[0.4] - t[0.0]
    high = d.index.get_level_values(0) > 0.24
    return dict(meas_dY_min=d.min(), meas_dY_max=d.max(), meas_dY_low_min=d[~high].min(), meas_dY_high_max=d[high].max())


for _k in (k_measured, k_f20, k_head, k_cross, k_profile, k_steps, k_feed, k_75, k_basis, k_sizes, k_ratio, k_cross_utot, k_props, k_tanks, k_refit):
    D.update(_k())
D.update(k_cause(keep=True))
assert D["n2_bubble_part_min"] > 0.5
_mix = {tag: span(min(D[a], D[b]), max(D[c], D[d])) for tag, a, b, c, d in (
    ("local", "gain_75_min", "gain_uniform_min", "gain_75_max", "gain_uniform_max"), ("overall", "utot_75_min", "utot_uniform_min", "utot_75_max", "utot_uniform_max"))}
MESSAGE = ("**In the model of Deshmukh et al. (2005) with 40 % of the gas entering through membranes, the formaldehyde yield falls as that gas gets richer in oxygen, "
           "at fixed overall feed (17/9 % CH3OH/O2, 275 °C) and bubble diameter factor.** With the overall velocity, the paper's definition, in the bubble diameter and rise formulas, nitrogen changes the yield by "
           f"{span(D['split_utot_total_min'], D['split_utot_total_max'])} points, 7.5 to 9 % oxygen by {_mix['overall']} and air by {span(D['utot_air_min'], D['utot_air_max'])}. "
           f"The local velocity, the page's choice, gives {span(D['c4_n2_min'], D['gain_n2_max'])}, {_mix['local']} and {span(D['gain_air_min'], D['c5_air_max'])}. "
           "The paper does not print the oxygen fraction of that gas. "
           f"Its eight measured pairs at 40 % differ by {span(D['meas_dY_min'], D['meas_dY_max'])} points.")
assert len(MESSAGE.split()) <= 120, len(MESSAGE.split())
display(Markdown(MESSAGE))
say("- **Conditions:** 17/9 % CH3OH/O2 overall at 275 °C (p. 5969), nine beds (0.15 to 0.25 m, 6 to 10 $u_{mf}$), $f_{db}$ = 0.9; each change is against the same feed without staging.\n"
    "- **7.5 to 9 % oxygen** follows by a mass balance from the 9 to 10 % that the paper gives for the distributor gas (p. 5967).\n"
    "- **Air** carries <<s:.0f>> % of the oxygen into the membranes and leaves <<o:.0f>> % at the distributor; the lower emulsion runs nearly out of it.\n"
    "- **Nitrogen:** most of the gain at the local velocity comes from the smaller bubbles that this velocity gives in the lower bed.\n"
    "- **Experiments** (Fig. 5, DIGITISED): staging 40 % of the gas changes the yield by <<a>> points at 0.15 and 0.20 m and by <<b:.2f>> and <<c:.2f>> in the two pairs at 0.25 m. With 20 % staged at 10 $u_{mf}$ (Fig. 11b, conversion times selectivity) the yield is <<p:.1f>> and <<q:.1f>> points above the unstaged one of Fig. 5 at 0.15 and 0.20 m and <<r:.1f>> points below it at 0.25 m. At 0.25 m and 8 $u_{mf}$ (Table 2) it is <<e:.1f>> points below that of Fig. 5c with the gas spread evenly over the three bundles, and <<d>> points below it with the six other splits. "
    "None of them separates staging the gas from staging the oxygen, "
    "so the message is about the model and not about the reactor.".replace("<<a>>", span(D["meas_dY_low_min"], D["meas_dY_max"])).replace("<<d>>", span(D["t2_below_uneven"], D["t2_below_max"])),
    p=D["f20_dY_15"], q=D["f20_dY_20"], r=-D["f20_dY_25"], e=D["t2_below_min"],
    s=D["feed_share_air"], o=D["feed_o2_air"], b=D["meas_dY_min"], c=D["meas_dY_high_max"])
say("**The other basis reverses the order at this feed.** Keep 9 % oxygen in the distributor gas and compare with the same unstaged feed: air then changes the yield by <<a>> points (<<t>> with the overall velocity) and nitrogen by <<n>>, but the total oxygen is no longer fixed "
    "(<<x:.1f>> % of all gas with air, <<y:.1f>> % with nitrogen). The fixed overall feed answers where to put a given amount of oxygen. The fixed distributor gas answers whether to add oxygen through the membranes when the distributor gas may hold no more."
    .replace("<<a>>", span(D["basis_air_min"], D["basis_air_max"], sign="+")).replace("<<t>>", span(D["basis_air_utot_min"], D["basis_air_utot_max"], sign="+")).replace("<<n>>", span(D["basis_n2_min"], D["basis_n2_max"], sign="+")), x=100 * (0.6 * 0.09 + 0.4 * 0.21), y=100 * 0.6 * 0.09)
say("**The paper's fit.** In the paper's fit the gain goes with smaller bubbles: its step in the factor from 0.9 to 0.8 is worth <<y>> points of yield in the page's model. The step that this model needs for the measured conversions (DIGITISED) depends on the oxygen "
    "fraction that is not printed, and on the velocity. With the local velocity it is <<a:+.3f>> with nitrogen and <<b:+.3f>> at 5 % O2, because the correlation then already gives smaller bubbles in the staged bed. With the overall velocity in the diameter and rise formulas it is <<d:.3f>> and <<e:.3f>>, and <<f:.3f>> at 9 %: a smaller factor is then needed at each of these oxygen fractions. Over four readings the step at 9 % is <<c>>; the printed step of -0.1 lies within that range. "
    "The authors define the factor as an effect of the membranes and the gas permeation (p. 5972) and support it with residence time tests, \"0.9-1.0 and 0.7-0.8\" (p. 5974)."
    .replace("<<y>>", span(D["step_Y_min"], D["step_Y_max"])).replace("<<c>>", span(D["refit_step_9_min"], D["refit_step_9_max"], 2)), a=D["refit_step_n2"], b=D["refit_step_5"], d=D["refit_step_utot_n2"], e=D["refit_step_utot_5"], f=REFIT["u_tot"]["step"][0.09][0])
say("**The authors' reasons** to stage the oxygen are safety, operation \"outside the flammability limits\", and yield: \"with distributive feeding of oxygen in a MAFBR the overall formaldehyde yield and throughput could be increased\" (p. 5966). "
    "The nitrogen case puts <<o:.0f>> % oxygen with <<m:.0f>> % methanol at the distributor, above the 9 to 10 % oxygen that the authors feed at the distributor, \"just under the flammability limits\" (p. 5967), so it is a comparison and not a proposal.", o=D["feed_o2_n2"], m=D["feed_ch3oh_n2"])
say("**Where the sign changes** depends on the velocity: at <<a>> % oxygen in the membrane gas with the local gas velocity in the closures, the page's choice, and at <<b>> % with the overall velocity, the paper's definition, in the diameter and rise formulas (root search at each of the nine conditions)."
    .replace("<<a>>", span(100 * D["xm_even_min"], 100 * D["xm_even_max"])).replace("<<b>>", span(100 * D["xm_even_utot_min"], 100 * D["xm_even_utot_max"])))
TIMES["main result"] = time.time() - _t

# %% [markdown]
# ### Staging at one bubble diameter factor
#
# The total feed is fixed at 17 % CH3OH and 9 % O2. If 40 % of the gas goes through the membranes, its oxygen fraction $x_m$ decides
# how much oxygen is left for the distributor:

# %%
print("x_m in the membrane gas   share of all O2 staged   O2 in the distributor gas   CH3OH in the distributor gas")
for v in M.X_M:
    _s, _o, _m = M.feed_split(0.4, (v,))
    print(f"{100 * v:12.0f} %            {100 * _s[0]:10.0f} %            {100 * _o[0]:12.0f} %            {100 * _m:14.0f} %")
say("So the loss with air is the loss of a bed whose lower part is fed with <<o:.0f>> % oxygen, while <<s:.0f>> % of all oxygen enters along the height.", o=D["feed_o2_air"], s=D["feed_share_air"])
FINE = np.linspace(0, 0.21, 22)
SF_ = M.sweep(x_m=FINE)
D["fine_step_max"] = float(np.diff(SF_["dY"], axis=1).max())
ONE = M.one_phase()
s_ = SWEEP[M.LOCAL]
print("change of the yield against the unstaged feed, points, f 0.9, F 0.4")
print("  H, m  u/u_mf   Y unstaged, %  " + "".join(f"x_m {100 * v:3.0f} %  " for v in M.X_M) + "  sign change at x_m")
for i, (H, N) in enumerate(M.NINE):
    print(f"  {H:.2f}   {N:3d}      {100 * s_['Y'][0][i]:6.2f}      " + "".join(f"{v:8.2f}   " for v in s_["dY"][i]) + f"  {100 * CROSS[i]:6.2f} %")

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
for i, H in enumerate(M.HEIGHTS):
    for j, N in enumerate(M.SPEEDS):
        ax[0].plot(100 * FINE, SF_["dY"][3 * i + j], color=f"C{i}", ls=("-", "--", ":")[j], label=f"{H:.2f} m, {N} $u_{{mf}}$")
ax[0].plot(100 * np.array(M.X_M), ONE["dY"], "k^-", lw=1, ms=5, label="one phase, no bubbles")
ax[0].axhline(0, color="0.4", lw=1)
ax[0].set(xlabel="O$_2$ in the membrane gas, %", ylabel="change of the HCHO yield, points", title="Staging 40 % of the gas at $f_{db}$ = 0.9")
ax[0].legend(fontsize=7, ncol=2)
_h_ = PROFILE["q"]["z"][:, 0] / PROFILE["q"]["H_f"][0]
for k, lab in enumerate(("not staged", "nitrogen staged", "air staged")):
    ax[1].semilogy(_h_, PROFILE["x"][:, k, M.O], "o-", ms=3, color=f"C{k}", label=f"O$_2$, {lab}")
    ax[1].semilogy(_h_, PROFILE["x"][:, k, M.M], "s--", ms=3, color=f"C{k}", alpha=0.6, label=f"CH$_3$OH, {lab}")
ax[1].set(xlabel="height in the expanded bed, z/H$_f$", ylabel="mole % in the emulsion gas", title="0.20 m, 10 $u_{mf}$: five emulsion tanks")
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()
say("The yield falls at every step of a scan of 22 compositions at all nine conditions (largest step <<m:.2f>> points). A membrane gas with 9 % O2, like the overall feed, changes the yield by <<u>> points: the sign then depends on the bed. "
    "The gas transfer $\\chi$ from emulsion to bubbles stays positive in all these cases (smallest value <<c:.2f>>), so the page's rule for negative $\\chi$ is not used.".replace("<<u>>", span(D["gain_uniform_min"], D["gain_uniform_max"])),
    m=D["fine_step_max"], c=SF_["chi_min"])

# %% [markdown]
# ### What causes the loss
#
# Three candidate causes are removed one at a time, each in its own run at all nine conditions: the formation of dimethyl ether
# ($k_{DME}=0$); the oxygen dependence of the three oxygen-dependent rates (the oxygen factor of the rates is held at its value for 9 % O2 down to a trace:
# the value at 9 % is multiplied by $x_{O_2}/(x_{O_2}+10^{-5})$, so it falls smoothly to zero below $10^{-5}$); and the consumption of oxygen (the rates as printed,
# with oxygen consumption set to zero). Each run is compared with the unstaged feed under the same change.

# %%
print("change of the yield with staged air, points        " + "".join(f"{H:.2f}/{N:<3d} " for H, N in M.NINE))
for lab, txt in (("printed", "all steps of the model"), ("no DME", "no DME formation"), ("no order", "oxygen factor held down to a trace"), ("no use", "oxygen not consumed")):
    print(f"  {txt:<48s}" + "".join(f"{v:7.1f}  " for v in CAUSE[lab]["dY"][:, 0]))
assert D["cause_no_dme_min"] > 0.5 and D["cause_no_order_min"] > 0.5 and D["cause_no_use_min"] > 0
say("**The loss is a shortage of oxygen in the lower emulsion:** it disappears, or nearly so, when the reactions consume no oxygen, and neither the formation of dimethyl ether nor the oxygen order of the rates explains it. Without DME formation <<a:.0f>> to <<b:.0f>> % of the loss stays, and with the oxygen factor held at its value for 9 % O2 down to a trace <<c:.0f>> to <<d:.0f>> %. If the reactions consume no oxygen the loss is gone with the local velocity, "
    "although the distributor gas still has only 1 % O2: air then gains <<e>> points. With the overall velocity in the diameter and rise formulas the same removal leaves <<k>> of the <<j>> points. At 0.20 m and 10 $u_{mf}$ the first emulsion tank holds <<o:.3f>> % O2 and <<m:.1f>> % CH3OH with staged air, against <<p:.1f>> % O2 without staging. "
    "That tank is the lowest fifth of the bed; with 20 emulsion tanks the first holds <<t:.3f>> %. **The loss is much smaller with a completely mixed emulsion:** the change is <<l>> points for the tested counts from 2 to 20 emulsion tanks "
    "and <<z:.1f>> for one.".replace("<<l>>", span(D["tanks_air_max"], D["tanks_air_min"])).replace("<<e>>", span(D["cause_no_use_min"], D["cause_no_use_max"]))
    .replace("<<k>>", span(D["cause_no_use_utot_min"], D["cause_no_use_utot_max"])).replace("<<j>>", span(D["utot_air_min"], D["utot_air_max"])),
    a=100 * D["cause_no_dme_min"], b=100 * D["cause_no_dme_max"], c=100 * D["cause_no_order_min"], d=100 * D["cause_no_order_max"],
    o=D["o2_first_air"], m=D["ch3oh_first_air"], p=D["o2_first_unstaged"],
    t=D["o2_first_air_20"], z=D["tanks_air_one"])
say("DME is a companion effect. At this condition, from 9 % O2 to air in the membranes, its selectivity rises by <<r:.1f>> points while the CO selectivity changes by less than <<c:.1f>> points. The last agrees with the paper's remark that oxygen distribution "
    "should have little effect on the product selectivities, \"since the reaction order in oxygen is identical for both reactions\" (p. 5971).", r=D["c8_dme_rise"], c=0.2)
assert D["c8_co_change"] < 0.2


# %% [markdown]
# ### Without bubbles
#
# The same feeds and kinetics in one gas phase of 20 tanks, with the catalyst mass scaled so that the unstaged feed reaches 84 %
# conversion. There are no bubbles, no exchange and no hydrodynamic closures. The paper has such curves too: Figs. 10a and 10b (p. 5973)
# draw plug flow without bubbles ("PFR, $f_{db}$ = 0, $e_{bn}$ = 0") at 0 and at 40 % permeation. The different membrane gases are the page's.

# %%
def k_drawn_gap(curve="PFR"):
    """Largest difference between one curve of Fig. 10 at 0 and at 40 % permeation (DIGITISED), points of X."""
    x = (lambda d: d[d.f_db == curve])(DATA["fig10"]).pivot(index="u_over_umf_room", columns="F", values="X").dropna()
    return dict(pfr_drawn_gap=100 * float((x[0.4] - x[0.0]).abs().max()))


def k_one(r=BASE, feed="fixed totals", root=False, x_m=M.X_M):
    a = ONE["activity"]
    d = dict(zip(x_m, M.one_phase(r, x_m=x_m, feed=feed, activity=a)["dY"]))
    out = {n: d[v] for n, v in (("one_n2", 0.0), ("one_uniform", 0.09), ("one_air", 0.21)) if v in d}
    out["one_step_max"] = np.diff(list(d.values())).max()
    if root:
        from pymrm.checks import find_roots
        f = find_roots(lambda v: M.one_phase(r, x_m=(v,), activity=a)["dY"][0], 0.0, 0.21, n_scan=12, xtol=1e-10)
        assert len(f["roots"]) == 1, f["message"]
        out["one_xm_even"] = f["roots"][0]
    return out


def k_one_cause(scale=1.0):
    """The three removals in one phase, air staged; ``scale`` multiplies the catalyst."""
    a = ONE["activity"] * scale
    return {n: M.one_phase(r, activity=a)["dY"][4] for n, r in (("one_no_dme", NO_DME), ("one_no_order", NO_ORDER), ("one_no_use", NO_USE))}


def k_one_full(mass=1.0, target=0.84):
    """One phase without bubbles at ``mass`` times the catalyst of the test condition (the full mass by default), nitrogen and air staged.

    ``target`` is the unstaged conversion that sets the smaller mass ``one_mass``.
    """
    d = M.one_phase(BASE, x_m=(0.0, 0.21), activity=mass)["dY"]
    a = ONE["activity"] if target == 0.84 else M.one_phase(BASE, target=target)["activity"]
    return dict(one_n2_full=d[0], one_air_full=d[1], one_mass=a)


D.update(k_one(root=True))
D.update(k_one_full())
D.update(k_drawn_gap())
D.update(k_one_cause())
say("With <<w:.2f>> times the catalyst mass of the test condition, so that the unstaged feed reaches <<x:.0f>> % conversion, nitrogen gives <<a:+.1f>> points, a membrane gas with 9 % O2 <<b:+.1f>>, air <<c:+.1f>>, and the sign changes at <<d:.1f>> % O2. "
    "**Without bubbles and at this smaller catalyst mass the signs are the same as in the two-phase model; the sizes differ. With the full mass nitrogen gives <<m:+.2f>> points and air <<n:+.1f>>.** "
    "With the smaller catalyst mass the causes weigh differently: with staged air <<e:+.1f>> points remain without DME formation, <<f:+.1f>> with the oxygen factor held at its value for 9 % O2 down to a trace, and <<g:+.1f>> without oxygen consumption, so here a slower reaction at low oxygen "
    "and the shortage both count. The paper's two plug-flow curves differ by at most <<h:.2f>> points of conversion at equal velocity (DIGITISED).", h=D["pfr_drawn_gap"], w=D["one_mass"], x=100 * ONE["X"][0], m=D["one_n2_full"], n=D["one_air_full"], a=D["one_n2"], b=D["one_uniform"], c=D["one_air"], d=100 * D["one_xm_even"], e=D["one_no_dme"], f=D["one_no_order"], g=D["one_no_use"])


# %% [markdown]
# ### Why nitrogen helps
#
# Staging nitrogen changes two things: less gas enters below (longer contact and other bubbles), and the gas that enters below is richer in both
# reactants. Two runs separate them. In the first, 40 % of the gas enters through the membranes with the composition of the total feed,
# methanol included, so only the place of the gas changes. In the second the flows are the same and all reactants move to the distributor.

# %%
def k_split(r=BASE, tag=""):
    p = M.split_gain(r)
    return {f"split{tag}_place_min": p["place"].min(), f"split{tag}_place_max": p["place"].max(), f"split{tag}_comp_min": p["composition"].min(),
            f"split{tag}_comp_max": p["composition"].max(), f"split{tag}_total_min": p["total"].min(), f"split{tag}_total_max": p["total"].max()}


D.update(k_split())
D.update(k_split(R_TOT, "_utot"))
D = {k: v for k, v in D.items() if k not in ("split_total_min", "split_total_max")}      # the same numbers as c4_n2_min, gain_n2_max
say("The place of the gas alone changes the yield by <<a>> points, the richer distributor gas by a further <<b>>. **At one factor the gain of nitrogen has two parts: the reactants all enter below, and the bubbles there are smaller. The place of the gas alone has either sign.**"
    .replace("<<a>>", span(D["split_place_min"], D["split_place_max"])).replace("<<b>>", span(D["split_comp_min"], D["split_comp_max"])))
say("**With the local velocity one factor is not one bubble size.** With nitrogen staged at 0.20 m, 10 $u_{mf}$ and $f_{db}$ 0.9 the mean bubble diameter over the 20 compartments is <<r:.2f>> times the unstaged one, and in the first compartment <<a:.1f>> mm against <<b:.1f>> mm. "
    "The table repeats the main result with the overall velocity in the diameter formula alone and in both the diameter and rise formulas.", r=D["db_ratio_n2"], a=D["db_first_n2"], b=D["db_first_unstaged"])
print("change of the yield, points, nine conditions             nitrogen          9 % O2            air")
for n, lab in (("local", "equal factor, local velocity"), ("db", "overall velocity in the diameter formula alone"), ("utot", "overall velocity in the diameter and rise formulas")):
    print(f"  {lab:<52s}" + "".join(f"{span(SIZES[n][:, j].min(), SIZES[n][:, j].max(), 2, '+'):<18s}" for j in range(3)))
say("Of the gain at one factor <<a:.0f>> to <<b:.0f>> % disappears in the last two rows. **Most of the gain at one factor disappears when the diameter formula uses the overall velocity. The authors name smaller bubbles as their second cause (p. 5970).** The loss with air stays in all three rows. With the overall velocity in "
    "the diameter and rise formulas, the place of the gas costs <<p>> points.".replace("<<p>>", span(-D["split_utot_place_max"], -D["split_utot_place_min"])), a=100 * D["n2_bubble_part_min"], b=100 * D["n2_bubble_part_max"])

# %% [markdown]
# ### Sixteen readings, other feeds and temperatures

# %%
_t = time.time()
for lab, r in M.READINGS.items():
    if lab not in SWEEP:
        SWEEP[lab] = M.sweep(r)
HEAD = {lab: M.headline(s) for lab, s in SWEEP.items()}
print(f"{'reading':<41s} nitrogen, points     9 % O2, points      air, points         largest step in x_m")
for lab, g in HEAD.items():
    print(f"{lab:<41s} {g['n2_min']:+6.2f} to {g['n2_max']:+5.2f}   {g['uni_min']:+6.2f} to {g['uni_max']:+5.2f}   {g['air_min']:+7.2f} to {g['air_max']:+7.2f}   {g['step_max']:+6.2f}")


def k_worst(extra=None):
    """C4 to C6 over all readings; ``extra`` adds the result of one more run (a defect)."""
    h = list(HEAD.values()) + ([extra] if extra else [])
    return dict(c4_worst=min(g["n2_min"] for g in h), c5_worst=max(g["air_max"] for g in h), c6_worst=max(g["step_max"] for g in h))


D.update(k_worst())
say("At all nine conditions under all sixteen readings nitrogen raises the yield (smallest gain <<a:.2f>> points), air lowers it (smallest loss <<b:.1f>> points) and the yield falls at each sampled step in $x_m$ (largest step <<c:.2f>> points). The verdict thresholds are CHOSEN: "
    "gain above 0, loss above 5 points, every step below 0. The sign for a membrane gas with 9 % O2 depends on the reading.", a=D["c4_worst"], b=-D["c5_worst"], c=D["c6_worst"])

print("the two gas properties without a source, points     nitrogen          9 % O2            air")
for n, lab in (("dg", f"D_g {D['dg_fuller']:.3g} m2/s (1966 table)"), ("mu 0.9", "viscosity 0.9 times the value used"), ("mu 1.1", "viscosity 1.1 times the value used")):
    print(f"  {lab:<47s}" + "".join(f"{span(PROPS[n][:, j].min(), PROPS[n][:, j].max(), 2, '+'):<18s}" for j in range(3)))

FLOW = 10 * BASE.u_unit * M.D_T**2 * 6e4 * 293.15 / BASE.T                        # L/min at 20 C for 10 u_mf
SLOW = [M.sweep(replace(r, u_unit=BASE.u_unit * 7.5 / FLOW), x_m=X3)["dY"] for r in (BASE, R_TOT)]
assert all((d[:, 0] > 0).all() and (d[:, 2] < -5).all() for d in SLOW)
say("**The flow of Fig. 1.** The inferred velocity is <<q:.1f>> L/min at 20 °C for 10 $u_{mf}$, about twice the 7.5 L/min that Fig. 1 (p. 5968) prints at the after burner. With the velocity scaled down to 7.5 L/min, nitrogen still raises and air still lowers the yield "
    "(by more than 5 points) at all nine conditions, with the local and with the overall velocity in the closures.", q=FLOW)

FEEDS = ((0.17, 0.09, 275), (0.20, 0.12, 275), (0.20, 0.12, 250), (0.20, 0.12, 300), (0.15, 0.073, 275), (0.15, 0.096, 275), (0.15, 0.122, 275),
         (0.10, 0.10, 275), (0.13, 0.10, 275), (0.20, 0.10, 275))


def k_feeds(feeds=FEEDS, feed="fixed totals", show=False):
    """Other feeds and temperatures; the velocity follows the gas expansion, the other properties stay."""
    step, n2, rich, rows = [], [], 0, 0
    for xM, xO, tc in feeds:
        r = replace(BASE, T=tc + 273.15, u_unit=BASE.u_unit * (tc + 273.15) / 548.15)
        for F in (0.4, 0.5):
            hi = min(0.21, xO / F - 1e-9)
            d = M.sweep(r, x_m=(0.0, xO / 2, xO, (xO + hi) / 2, hi), F=F, pairs=((0.15, 10), (0.20, 10), (0.30, 10), (0.20, 6)), xM=xM, xO=xO, feed=feed)["dY"]
            step.append(np.diff(d, axis=1).max())
            n2.append(d[:, 0].min())
            rich += bool(d[:, -1].max() > 0)
            rows += 1
            if show:
                print(f"  {100 * xM:4.0f} / {100 * xO:4.1f} %  {tc} C  F {F}   {d[:, 0].min():+6.2f} to {d[:, 0].max():+5.2f}   {100 * hi:5.1f} %: {d[:, -1].min():+7.2f} to {d[:, -1].max():+7.2f}   {np.diff(d, axis=1).max():+.2f}")
    return dict(feeds_step_max=max(step), feeds_n2_min=min(n2), feeds_rich_gain=rich), rows


print("\nCH3OH / O2 overall, temperature, staged part;  nitrogen;  richest membrane gas;  largest step in x_m  (0.15, 0.20, 0.30 m at 10 u_mf, 0.20 m at 6 u_mf; f 0.9)")
_f, _n = k_feeds(show=True)
D.update(_f)


def k_feeds_utot(tc=250.0):
    """Nitrogen at 20/12 %, overall velocity in the diameter and rise formulas, 40 and 50 % staged, four beds: points of yield."""
    r = replace(R_TOT, T=tc + 273.15, u_unit=BASE.u_unit * (tc + 273.15) / 548.15)
    d = np.concatenate([M.sweep(r, x_m=(0.0, 0.06), F=F, pairs=((0.15, 10), (0.20, 10), (0.30, 10), (0.20, 6)), xM=0.20, xO=0.12)["dY"][:, 0] for F in (0.4, 0.5)])
    return dict(feeds_n2_utot_min=d.min(), feeds_n2_utot_max=d.max())


D.update(k_feeds_utot())
say("Feeds and temperatures of the paper's Figs. 2 to 4 and similar ones, with the local velocity: the yield falls at each sampled step in $x_m$ in all <<n:d>> rows (largest step <<a:.2f>> points) and nitrogen gains in every row (at least <<b:.2f>> points). With the overall velocity in the diameter and rise formulas nitrogen changes the yield by <<v>> points at 20/12 % and 250 °C. But the loss with the richest membrane gas is not general: in <<k:d>> of the rows "
    "it still gains at some condition. Several of the largest losses in this sweep occur at feeds with little oxygen per methanol, including 17/9.".replace("<<v>>", span(D["feeds_n2_utot_min"], D["feeds_n2_utot_max"], 2)),
    n=_n, a=D["feeds_step_max"], b=D["feeds_n2_min"], k=D["feeds_rich_gain"])
TIMES["readings and feeds"] = time.time() - _t

# %% [markdown]
# ### The bubble factor: staging and smaller bubbles apart
#
# Fig. 10 of the paper draws model curves for several factors at both permeation ratios. Its own markers at $f_{db}$ = 0.8 therefore
# show what staging adds at one bubble diameter factor (DIGITISED; the bed height of these curves, 0.25 m, is inferred).

# %%
def k_fig10(f_curves=0.8, step=(0.9, 0.8)):
    g = fig10_split(f_curves, step)
    return dict(c9_gain_max=max(v[0] for v in g.values()), c9_step_min=min(v[1] for v in g.values()), c9_gain_min=min(v[0] for v in g.values()))


D.update(k_fig10())
_s = M.factor_steps(pairs=[(0.25, N) for N in (10, 8, 6)])["X"]


def staged_x(r, x_m):
    """Staging 40 % at f 0.8 and 0.25 m, points of conversion at 10, 8 and 6 u_mf."""
    x = M.solve(C(0.25, np.repeat([10, 8, 6], 2), np.tile([0.0, 0.4], 3), 0.8, np.tile([0.09, x_m], 3)), r)["X"].reshape(3, 2)
    return 100 * (x[:, 1] - x[:, 0])


COMP = [(n, v, staged_x(r, v)) for n, r in (("local", BASE), ("overall", R_TOT)) for v in (0.0, 0.075, 0.09)]
print("points of conversion at 0.25 m: staging 40 % at f 0.8")
print("  u/u_mf   drawn (Fig. 10)   " + "".join(f"{n} {100 * v:.1f} %".ljust(16) for n, v, _ in COMP) + " (velocity, O2 in the membrane gas)")
for i, (N, g) in enumerate(fig10_split().items()):
    print(f"  {N:4d}     {g[0]:+6.2f}            " + "".join(f"{d[i]:+6.2f}".ljust(16) for *_, d in COMP))
print("points of conversion at 0.25 m: step f 0.9 -> 0.8, not staged")
for i, (N, g) in enumerate(fig10_split().items()):
    print(f"  {N:4d}     drawn {g[1]:+6.2f}   computed {_s['step'][i]:+6.2f}")
assert all((d > 0).all() for _, v, d in COMP if v == 0)
_H, _N = np.array(M.NINE, float).T
BUB = {(n, v): 100 * (M.solve(C(_H, _N, 0.4, 0.8, v), replace(r, membrane="bubbles"))["X"] - M.solve(C(_H, _N, 0.4, 0.8, v), r)["X"]) for n, r in (("local", BASE), ("overall", R_TOT)) for v in (0.0, 0.09)}
say("In the paper's own curves staging at one factor adds no conversion at these three velocities (at most <<a:.1f>> points), and the step in the factor adds <<b:.1f>> points or more. Over the page's nine conditions the step 0.9 to 0.8 is worth <<x>> points of conversion and "
    "<<y>> points of yield.".replace("<<x>>", span(D["step_X_min"], D["step_X_max"])).replace("<<y>>", span(D["step_Y_min"], D["step_Y_max"])),
    a=D["c9_gain_max"], b=D["c9_step_min"])
say("**The gas in the membranes was not nitrogen alone:** \"additional oxygen and nitrogen were fed via the membranes\" (part 2, p. 5967). Two results of the authors agree with that. In their curves of Fig. 10 at $f_{db}$ = 0.8 staging lowers the conversion by <<a:.1f>> to <<b:.1f>> points (DIGITISED, inferred bed height), and the model gives a rise with nitrogen at both velocities tried. "
    "And they report that conversions were \"grossly underpredicted\" when all membrane gas enters the bubbles (part 1, p. 5963). In the model with nitrogen that change moves the conversion by less than <<c:.1f>> points at the nine conditions ($f_{db}$ = 0.8, both velocities); at 9 % O2 it costs <<d>> points, which is not a gross underprediction either.".replace("<<d>>", span(-max(BUB[n, 0.09].max() for n in ("local", "overall")), -min(BUB[n, 0.09].min() for n in ("local", "overall")))),
    a=-D["c9_gain_max"], b=-D["c9_gain_min"], c=0.4)
assert max(np.abs(BUB[n, 0.0]).max() for n in ("local", "overall")) < 0.4

_t = time.time()


def k_fit(**kw):
    f = M.fit_drawn(DATA["fig10"], DATA["fig5"], **kw) if kw else FIT
    return dict(c10_f0=f["ls", 0.0], c10_f40=f["ls", 0.4], c10_step=f["step"], c10_se=f["se"])


D.update(k_fit())
_f20, _f30 = (M.fit_drawn(DATA["fig10"], DATA["fig5"], height=h) for h in (0.20, 0.30))
say("**The paper's fit follows from its own curves (DIGITISED).** Least squares on the measured conversions of Fig. 5, with the curves of Fig. 10 interpolated linearly in the factor, gives <<a:.3f>> without and <<b:.3f>> with 40 % staging, which round to the printed 0.9 and 0.8. "
    "Paired over the eight conditions the step is <<s:.3f>> ± <<e:.3f>>. This rests on the inferred bed height of the curves: 0.20 m would give <<c:.2f>> and <<d:.2f>>, and 0.30 m <<g:.2f>> and <<h:.2f>>.",
    a=D["c10_f0"], b=D["c10_f40"], s=D["c10_step"], e=D["c10_se"], c=_f20["ls", 0.0], d=_f20["ls", 0.4], g=_f30["ls", 0.0], h=_f30["ls", 0.4])

print("fit in the page's model: factor without staging and difference of fitted factors at 40 % staging (paired jackknife error)")
_more = {"baseline": LOW, "u_tot": LOW_TOT}
for lab, v in REFIT.items():
    print(f"  {lab:<16s} f(0 %) {v['f0'][0]:.3f} (rms {v['f0'][1]:.2f} points)   " + "   ".join(f"x_m {100 * x:.1f} %: {a:+.3f} ± {e:.3f}" for x, (a, e) in {**_more.get(lab, {}), **v["step"]}.items()))
say("**The fitted change in the bubble diameter factor depends on $x_m$.** With the page's model the step that the measured conversions need is <<a:.2f>> at $x_m$ = 9 % and <<b:.2f>> with air. Over the four readings the step at 9 % runs from <<l:.2f>> to <<h:.2f>>, on both sides of the printed -0.1. With nitrogen it is <<n:+.3f>> and at 5 % O2 <<f:+.3f>> with the local velocity, and <<p:.3f>> and <<q:.3f>> with the overall velocity in the diameter and rise formulas: the sign of the step then depends on the velocity too. In the four readings tested, the fitted step with air is at least <<c:.2f>> more negative than at 9 % O2.",
    a=D["refit_step_9"], b=D["refit_step_21"], c=-D["c11_worst"],
    l=D["refit_step_9_min"], h=D["refit_step_9_max"], n=D["refit_step_n2"], f=D["refit_step_5"], p=D["refit_step_utot_n2"], q=D["refit_step_utot_5"])
TIMES["refits"] = time.time() - _t

# %% [markdown]
# **What the paper says about $x_m$.** The words are quoted in the Background. If the bottom gas has "9-10%" O2 (p. 5967) and the total feed 9 %, the membrane gas at $F$ = 0.4 has
# 7.5 to 9 %. In the runs of Fig. 3 half of the gas is staged and the total feed has 10 % O2 (p. 5967), so the
# membrane gas has at most 20 %, less than air. These are bounds from an oxygen balance. The page assigns no value to the paper.
#
# ### The page's model against the paper's drawn curves
#
# The two-phase figure scores use the inputs specified for each reading. Figs. 8 and 9 do not print the permeation ratio; the page takes 0 %, because the measured point in them is the
# 0 % run. Fig. 8 is scored at 2 and 4 emulsion tanks, which divide 20.

# %%
_t = time.time()
SCORE = {lab: M.scores(DATA, r) for lab, r in M.READINGS.items()}
KEYS = ("fig8", "fig9", "fig10_low", "fig10", "fig11")
print("rms difference in conversion, points (DIGITISED)   Fig. 8    Fig. 9   Fig. 10, N<=10   Fig. 10, all   Fig. 11   drawn/computed S_CO, Fig. 11a")
for lab, q in SCORE.items():
    print(f"  {lab:<46s}" + "".join(f"{q[k]:9.2f}" + "     " * (k.startswith('fig10')) for k in KEYS) + f"     {q['co_ratio'].min():.2f} to {q['co_ratio'].max():.2f}" + (f"   (no expanded bed at {q['no_bed']} of 53 points)" if q["no_bed"] else ""))
B0 = SCORE[M.LOCAL]


def k_scores(name=M.LOCAL):
    q = SCORE[name]
    return {f"rms_{k}": q[k] for k in KEYS}


def k_co(extra=None):
    """Drawn over computed CO selectivity of Fig. 11a over the readings (and one more run)."""
    q = [v["co_ratio"] for v in SCORE.values()] + ([extra["co_ratio"]] if extra else [])
    return dict(c13_ratio_min=min(v.min() for v in q), c13_ratio_max=max(v.max() for v in q))


def k_pfr(p=PFR):
    return dict(c12_rms=p[1], c12_scale=p[0])


def k_same(f9=0.9, f10=("0.9", "0.8")):
    """The drawn model at one condition in two figures: gaps in conversion, points."""
    a, b, c = DATA["fig9"], DATA["fig10"], DATA["fig11"]
    x9 = float(a[a.f_db == 0.9].X_pct.iloc[0]) if f9 == 0.9 else float(a[a.f_db.isin([0.95, 1.05])].X_pct.mean())

    def x10(F, f):
        return 100 * float(b[(b.F == F) & (b.f_db == f) & (b.u_over_umf_room == 10)].X.iloc[0])

    def x11(F, H):
        return float(c[(c.F == F) & np.isclose(c.H_packed_m, H) & (c.quantity == "X")].value_pct.iloc[0])
    g = (x9 - x11(0, 0.20), x10(0, f10[0]) - x11(0, 0.25), x10(0.4, f10[1]) - x11(0.4, 0.25))
    return dict(c14_gap_1=g[0], c14_gap_2=g[1], c14_gap_3=g[2], c14_min=min(g))


def k_co89(factors=()):
    """Drawn over computed CO selectivity in Figs. 8 (2 and 4 emulsion tanks) and 9."""
    r, a, b = replace(BASE, factors=factors), DATA["fig9"], DATA["fig8"]
    q = [a.S_CO_pct.to_numpy() / (100 * M.solve(C(0.20, 10, 0.0, a.f_db.to_numpy(float)), r)["SCO"])]
    q += [g.S_CO_pct.to_numpy() / (100 * M.solve(C(g.H_packed_m.to_numpy(float), 10, 0.0, 1.0), r, n_e=int(n))["SCO"]) for n, g in b[b.N_e.isin([2, 4])].groupby("N_e")]
    q = np.concatenate(q)
    return dict(co89_ratio_min=q.min(), co89_ratio_max=q.max())


def k_pfr_tanks(factors=()):
    return {f"pfr_tanks_{n}": M.tank_match(DATA["fig10"], n, factors) for n in (5, 20)}


for _k in (k_scores, k_co, k_pfr, k_same, k_co89, k_pfr_tanks):
    D.update(_k())
_best = {k: min(SCORE, key=lambda n: SCORE[n][k]) for k in KEYS}

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, F, fs in ((ax[0], 0.0, ("1.0", "0.9", "0.8")), (ax[1], 0.4, ("1.0", "0.8", "0.6"))):
    d = DATA["fig10"]
    for i, f in enumerate(fs):
        g = d[(d.F == F) & (d.f_db == f)]
        a.semilogx(g.tau_s, 100 * g.X, "os^"[i], color=f"C{i}", mfc="none", label=f"drawn, f {f}")
        m = (B0["fig"] == 10) & (B0["F"] == F) & np.isclose(B0["f"], float(f))
        a.semilogx(g.tau_s, 100 * B0["X"][m], "-", color=f"C{i}")
    g = d[(d.F == F) & (d.f_db == "PFR")]
    a.semilogx(g.tau_s, 100 * g.X, "kx", label="drawn, PFR")
    if F == 0:
        a.semilogx(g.tau_s, 100 * M.homogeneous_pfr(M.damkohler(C(0.25, g.u_over_umf_room), BASE, BASE.u_unit * g.u_over_umf_room.to_numpy(float))), "k-", lw=1)
    a.minorticks_off()
    a.set_xticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
    a.set(xlabel="τ of Fig. 10, s", ylabel="CH$_3$OH conversion, %", title=f"Fig. 10, {100 * F:.0f} % staged (lines: computed)")
    a.legend(fontsize=7)
g, m = DATA["fig11"], DATA["fig11m"]
co = g[(g.F == 0) & (g.quantity == "S_CO")]
mm = m[(m.F == 0) & (m.quantity == "S_CO")]
ax[2].plot(co.H_packed_m, co.value_pct, "k--", label="drawn model, Fig. 11a")
ax[2].plot(mm.H_packed_m, mm.value_pct, "k^", mfc="none", label="measured")
ax[2].plot(co.H_packed_m, co.value_pct / B0["co_ratio"], "C0o-", label="computed, printed constants")
ax[2].set(xlabel="packed height, m", ylabel="CO selectivity, %", ylim=(0, 7), title="CO selectivity, not staged")
ax[2].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %%
say("**Conversion.** The baseline differs from the drawn curves by <<a:.1f>> to <<b:.1f>> points (rms) in Figs. 8, 9 and 11 and by <<c:.1f>> points at 6 to 10 $u_{mf}$ in Fig. 10. The exponent $z/D_T$ gives <<d:.1f>> points in Fig. 11. No reading is best on every figure, and no reading comes "
    "within the reading error (0.1 to 0.2 points) on any of these scores. The page keeps the printed forms.", a=min(D["rms_fig8"], D["rms_fig9"], D["rms_fig11"]), b=max(D["rms_fig8"], D["rms_fig9"], D["rms_fig11"]),
    c=D["rms_fig10_low"], d=SCORE["exp(-0.55 z/D_T)"]["fig11"])
assert len(set(_best.values())) > 1 and min(SCORE[_best[k]][k] for k in KEYS) > 0.2
say("**Carbon monoxide.** The CO selectivity that Fig. 11a draws is <<a:.2f>> to <<b:.2f>> times the computed one over its four heights and the sixteen readings; in Figs. 8 and 9 the ratio is <<c:.2f>> to <<d:.2f>> in the baseline. The CO selectivity of Fig. 11a is not reproduced by the printed constants with any of these readings.", a=D["c13_ratio_min"], b=D["c13_ratio_max"], c=D["co89_ratio_min"], d=D["co89_ratio_max"])
say("**Kinetics alone.** The curve \"PFR, $f_{db}$ = 0, $e_{bn}$ = 0\" of Fig. 10a contains no bubbles. The printed kinetics in plug flow miss its nine markers by <<a:.1f>> points (rms) even at the best catalyst-to-flow ratio (<<b:.2f>> times the page's): scanning ratios from 0.05 to 2.7 times the page's and refining the sampled minimum, the printed "
    "kinetics in plug flow do not reproduce the drawn curve. Without the water term ($K_{H2O}=0$) the difference is <<c:.1f>> points at a ratio of <<d:.2f>>. That is an observation, not an explanation. Read as a cascade of tanks in one phase, the printed kinetics miss the curve by <<e:.2f>> points with 20 tanks and <<f:.2f>> with 5, each at its best ratio.",
    e=D["pfr_tanks_20"], f=D["pfr_tanks_5"], a=D["c12_rms"], b=D["c12_scale"], c=PFR_NW[1], d=PFR_NW[0])
say("**The drawn curves among themselves.** Three conditions appear in two figures. The model conversions differ by <<a:.1f>> points (Fig. 9 against 11a, not staged, 0.20 m, $f$ 0.9), <<b:.1f>> (Fig. 10a against 11a, 0.25 m, $f$ 0.9) and <<c:.1f>> points (Fig. 10b against 11c, 40 % staged, 0.25 m, $f$ 0.8). "
    "The first gap assumes that Fig. 9 is drawn for 0 % permeation, the other two rest on the inferred height of Fig. 10. With these assumptions no single set of inputs redraws all the figures.", a=D["c14_gap_1"], b=D["c14_gap_2"], c=D["c14_gap_3"])


def k_splits(x=SPLITS[0.09], others=()):
    return dict(c16_spread=max([np.ptp(x), *others]))


_o = [np.ptp(M.bundle_splits(r)) for lab, r in M.READINGS.items() if r is not BASE]
D.update(k_splits(others=_o))
say("**Splits over the bundles.** For the seven splits of Table 2 (20 % staged) the model with $x_m$ = 9 % gives conversions within <<a:.2f>> points of each other (at most <<b:.2f>> under the sixteen readings); the measured ones spread over <<c:.2f>> points. "
    "The gas of each bundle is spread over 4.8 cm (CHOSEN). With air the spread is <<d:.2f>> points.", a=np.ptp(SPLITS[0.09]), b=D["c16_spread"], c=D["t2_spread"], d=np.ptp(SPLITS[0.21]))
TIMES["figures of the paper"] = time.time() - _t

# %% [markdown]
# ## Validation
#
# Two routes use different solvers: the same discretised tanks solved one after the other, and the
# limit of infinitely many tanks as an initial-value problem (`solve_ivp`). All three share the functions for the rates and the closures; those are
# checked by the check table, whose script has its own.

# %%
_t = time.time()


def k_routes(outlet="tank"):
    return dict(c1_gap=M.route_gap(outlet))


def k_grid(**kw):
    g = M.grid_study(**kw)
    if not kw:
        GRID.update(g)
    return dict(c2_order_min=g["orders"].min(), c2_order_max=g["orders"].max(), c2_self_min=g["self_order"].min(), c2_self_max=g["self_order"].max(), c3_gap=g["rich_gap"].max())


GRID = {}
D.update(k_routes())
D.update(k_grid())


def k_atoms(nu_dme_hcho=2.0):
    q = M.solve(C(0.20, 10, 0.4, 0.8), replace(BASE, nu_dme_hcho=nu_dme_hcho), balance=False)
    return dict(c18_atoms=max(abs(q["C"][0]), abs(q["O"][0]), *([s["atoms"] for s in SWEEP.values()] if nu_dme_hcho == 2.0 else [])))


D.update(k_atoms())
print("plug-flow limit, equal number of tanks in both phases, cells stretched by e^3; conversion")
for i, lab in enumerate(("F 0,   f 0.9", "F 0.4, f 0.8")):
    print(f"  {lab}: 160, 320, 640 cells {GRID['X'][0, i]:.6f} {GRID['X'][1, i]:.6f} {GRID['X'][2, i]:.6f};  solve_ivp {GRID['exact'][i]:.6f};  orders against solve_ivp "
          f"{GRID['orders'][0, i]:.3f} {GRID['orders'][1, i]:.3f};  order from the three grids {GRID['self_order'][i]:.3f};  Richardson minus solve_ivp {2 * GRID['X'][2, i] - GRID['X'][1, i] - GRID['exact'][i]:+.1e}")
say("**Tanks.** The coupled solve and the marched tanks agree in $X$ and $S_{CO}$ within $10^{-10}$ (here <<a:.0e>>) at sixteen cases: four beds from 6 to 100 $u_{mf}$, $F$ 0 and 0.4, 5 and 20 emulsion tanks.", a=D["c1_gap"])
say("**Plug-flow limit.** The orders against `solve_ivp` run from <<a:.3f>> to <<b:.3f>> (window 0.95 to 1.10, CHOSEN, for this definition of the order). From the three grids alone they are <<c:.3f>> and <<d:.3f>>. The Richardson value from 320 and 640 cells agrees with `solve_ivp` within <<e:.0e>>. The cells are "
    "stretched because the bubble flow develops within the first centimetres.", a=D["c2_order_min"], b=D["c2_order_max"], c=D["c2_self_min"], d=D["c2_self_max"], e=1e-5)
_ne = [100 * M.solve(C(0.20, 10, 0.0, 1.0), n_e=n)["X"][0] for n in (1, 2, 4, 5, 10, 20)]
print("emulsion tanks 1, 2, 4, 5, 10, 20 (0.20 m, 10 u_mf, f 1): X =", " ".join(f"{v:.2f}" for v in _ne), "%")
say("**Identities.** Carbon and oxygen close within $10^{-10}$ (here <<a:.0e>>) in every solve of the sweeps. This holds by construction once Newton has converged and tests the coding only. Solves that needed a restart: <<r:d>>.", a=D["c18_atoms"], r=len(M.RESTARTS))
TIMES["validation"] = time.time() - _t

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The verdict windows are CHOSEN. The break table injects one defect or one competing reading at a time and reruns the function that makes the claim.

# %%
def V(rtol=1e-4, note=None):
    return "value", dict(rtol=rtol, note=note)


def Bd(note=None, basis="chosen", **lim):
    return "bound", dict(basis=basis, note=note, **lim)


DIG = "DIGITISED"
SPEC = dict(
    c1_gap=Bd("coupled solve against marched tanks, X and S_CO, 16 cases", "tolerance", max=1e-10),
    c2_order_min=Bd("order of X against solve_ivp, 160 to 640 stretched cells", min=0.95, max=1.10),
    c2_order_max=Bd("the same, largest", min=0.95, max=1.10),
    c2_self_min=V(1e-3, "order from the three grids alone"), c2_self_max=V(1e-3, "order from the three grids alone"),
    c3_gap=Bd("Richardson value of X against solve_ivp", max=1e-5),
    c4_n2_min=Bd("points of yield, nitrogen against no staging, smallest of nine conditions", min=0.0),
    c4_worst=Bd("the same, smallest over sixteen readings", min=0.0),
    c5_air_max=Bd("points of yield, air against no staging, largest of nine conditions", max=-5.0),
    c5_worst=Bd("the same, largest over sixteen readings", max=-5.0),
    c6_step_max=Bd("largest step of the yield between neighbouring x_m, points", max=0.0),
    c6_worst=Bd("the same over sixteen readings", max=0.0),
    fine_step_max=Bd("the same on 22 values of x_m, baseline", max=0.0),
    gain_n2_max=V(), gain_uniform_min=V(), gain_uniform_max=V(), gain_air_min=V(), gain_n2_test=V(), gain_air_test=V(),
    xm_even_min=V(1e-5), xm_even_max=V(1e-5), xm_even_test=V(1e-5),
    c8_co_change=Bd("points of S_CO, x_m 9 % to 21 %, test condition", max=0.2),
    c8_dme_rise=Bd("points of S_DME, x_m 9 % to 21 %, test condition", min=5.0),
    cause_no_dme_min=Bd("part of the loss with air that stays without DME formation, smallest of nine", min=0.5), cause_no_dme_max=V(),
    cause_no_order_min=Bd("part that stays without an order in oxygen, smallest of nine", min=0.5), cause_no_order_max=V(),
    cause_no_use_min=Bd("points gained with air if no oxygen is consumed, smallest of nine", min=0.0), cause_no_use_max=V(),
    o2_first_unstaged=V(1e-3), o2_first_air=V(1e-3), ch3oh_first_air=V(1e-3), o2_last_air=V(1e-3),
    one_n2=V(), one_uniform=V(), one_air=V(), one_step_max=Bd("one phase: largest step of the yield in x_m", max=0.0), one_xm_even=V(1e-5),
    one_no_dme=V(), one_no_order=V(), one_no_use=V(),
    one_mass=V(1e-4, "catalyst mass without bubbles over that of the test condition, unstaged conversion 84 %"),
    one_n2_full=V(1e-4, "points of yield, one phase, nitrogen, full catalyst mass"), one_air_full=V(1e-4, "points of yield, one phase, air, full catalyst mass"),
    split_place_min=V(), split_place_max=V(), split_comp_min=V(), split_comp_max=V(),
    split_utot_place_min=V(), split_utot_place_max=V(), split_utot_comp_min=V(), split_utot_comp_max=V(), split_utot_total_min=V(), split_utot_total_max=V(),
    feeds_step_max=Bd("largest step in x_m over ten feeds, F 0.4 and 0.5", max=0.0), feeds_n2_min=Bd("smallest gain with nitrogen over the same", min=0.0),
    feed_share_air=V(1e-9), feed_o2_air=V(1e-9), feed_share_uniform=V(1e-9), feed_share_15=V(1e-9), feed_o2_n2=V(1e-9), feed_ch3oh_n2=V(1e-9),
    c9_gain_max=Bd(DIG + " Fig. 10, staging at f 0.8, points of X", max=0.4), c9_gain_min=V(1e-6, DIG),
    c9_step_min=Bd(DIG + " Fig. 10, step f 0.9 to 0.8, points of X", min=1.0),
    step_X_min=V(), step_X_max=V(), step_Y_min=V(), step_Y_max=V(),
    c10_f0=Bd(DIG + ", rounds to 0.9; bed height of the curves inferred", min=0.85, max=0.95), c10_f40=Bd(DIG + ", rounds to 0.8", min=0.75, max=0.85),
    c10_step=V(1e-5, DIG), c10_se=V(1e-5, DIG),
    c11_worst=Bd(DIG + " conversions; step at 21 % minus step at 9 %, largest of four readings", max=-0.1),
    refit_f0=V(1e-4, DIG), refit_step_9=V(1e-3, DIG), refit_step_21=V(1e-3, DIG),
    c12_rms=Bd(DIG + " plug-flow curve, points of X at the best catalyst-to-flow ratio", min=2.0), c12_scale=V(1e-3, DIG),
    c13_ratio_min=Bd(DIG + " Fig. 11a, drawn over computed S_CO, four heights and sixteen readings", min=2.0), c13_ratio_max=V(1e-4, DIG),
    c14_min=Bd(DIG + ", smallest of three gaps between two drawings of one condition, points of X", min=1.0),
    c14_gap_1=V(1e-6, DIG), c14_gap_2=V(1e-6, DIG), c14_gap_3=V(1e-6, DIG),
    c15_row6=Bd("points, row 40/40/20 of Table 2", min=0.1), c15_others=Bd("points, half units of X, S and Y", max=0.0143), t2_S_from_Y=V(1e-6), t2_r=V(1e-6), t2_spread=V(1e-6),
    t2_below_min=V(1e-6, DIG + " unstaged yield of Fig. 5c minus the yields of Table 2, smallest of seven (even split)"), t2_below_max=V(1e-6, DIG + " the same, largest"), t2_below_uneven=V(1e-6, DIG + " the same, smallest of the six uneven splits"),
    **{k: V(1e-6, DIG + " Fig. 11b (20 % staged) minus Fig. 5 (unstaged), 10 u_mf, points of yield") for k in ("f20_dY_15", "f20_dY_20", "f20_dY_25")},
    feeds_n2_utot_min=V(note="points of yield with nitrogen, 20/12 %, 250 C, overall velocity, 40 and 50 % staged"), feeds_n2_utot_max=V(note="the same, largest"),
    c16_spread=Bd("points of X over seven splits, x_m 9 %, largest of sixteen readings", max=0.3),
    c17_corr=V(1e-6, "10 u_mf (room) in units of u_mf at 548 K, printed correlation at both temperatures"), c17_corr_spread=Bd("its spread over 75, 112.5 and 150 um", max=0.1),
    c17_sieve_min=V(1e-6, "the inferred velocity over u_mf at 548 K, 150 um"), c17_sieve_max=V(1e-6, "the same, 75 um"),
    dg_fuller=V(1e-6, "CH3OH in N2, Fuller, Schettler and Giddings (1966), m2/s"),
    gain_75_min=V(), gain_75_max=V(),
    utot_75_min=V(note="points of yield, 7.5 % O2, overall velocity in the diameter and rise formulas"), utot_75_max=V(note="the same, largest of nine conditions"),
    cause_no_use_utot_min=V(note="points left with air if no oxygen is consumed, overall velocity"), cause_no_use_utot_max=V(note="the same, largest of nine conditions"),
    basis_air_utot_min=V(note="points of yield, air, 9 % O2 kept in the distributor gas, overall velocity"), basis_air_utot_max=V(note="the same, largest"),
    **{k: V(1e-6, DIG + " Fig. 5, 40 % staged minus not staged, points of yield") for k in ("meas_dY_min", "meas_dY_max", "meas_dY_low_min", "meas_dY_high_max")},
    pfr_drawn_gap=Bd(DIG + " Fig. 10a and 10b, plug-flow curves at 0 and 40 %, points of X", max=0.3),
    **{f"basis_{k}": V(note="points of yield, 9 % O2 kept in the distributor gas, total oxygen varies") for k in ("n2_min", "n2_max", "air_min", "air_max")},
    **{f"db_{k}": V(note="points of yield, overall velocity in the diameter formula alone") for k in ("n2_min", "n2_max", "uniform_min", "uniform_max", "air_min", "air_max")},
    **{f"utot_{k}": V(note="points of yield, overall velocity in the diameter and rise formulas") for k in ("uniform_min", "uniform_max", "air_min", "air_max")},
    n2_bubble_part_min=Bd("part of the nitrogen gain that disappears when the overall velocity is used in the bubble formulas, smallest of nine conditions and two readings", min=0.5), n2_bubble_part_max=V(),
    db_ratio_n2=V(note="mean bubble diameter, nitrogen staged over not staged, test condition"), db_first_unstaged=V(note="mm"), db_first_n2=V(note="mm"),
    xm_even_utot_min=V(1e-5), xm_even_utot_max=V(1e-5),
    **{f"{p}_{k}": V() for p in ("dg", "mu") for k in ("n2_min", "n2_max", "air_min", "air_max")},
    tanks_air_one=V(1e-3, "points of yield with air, one emulsion tank"), tanks_air_min=V(), tanks_air_max=V(note="2 to 20 emulsion tanks"), o2_first_air_20=V(1e-3),
    refit_step_n2=V(1e-3, DIG), refit_step_5=V(1e-3, DIG), refit_step_utot_n2=V(1e-3, DIG + ", overall velocity"), refit_step_utot_5=V(1e-3, DIG + ", overall velocity"), refit_step_9_min=V(1e-3, DIG), refit_step_9_max=V(1e-3, DIG),
    co89_ratio_min=V(1e-4, DIG), co89_ratio_max=V(1e-4, DIG), pfr_tanks_5=V(1e-3, DIG), pfr_tanks_20=V(1e-3, DIG),
    c18_atoms=Bd("carbon and oxygen in every solve of the sweeps", "identity", max=1e-10),
    o2_order_9=V(1e-6), o2_order_2=V(1e-6),
    **{f"rms_{k}": V(1e-4, DIG) for k in ("fig8", "fig9", "fig10_low", "fig10", "fig11")},
)
COUNTS = dict(c7_inside=dict(margin=D["c7_margin"], min_margin=1e-4, note="of nine roots inside 3 to 12 % O2; window CHOSEN"),
              feeds_rich_gain=dict(note="of twenty rows in which the richest membrane gas still gains somewhere"))
for name, (kind, opt) in SPEC.items():
    getattr(claims, kind)(name, float(D[name]), **{k: v for k, v in opt.items() if v is not None})
for name, opt in COUNTS.items():
    claims.exact(name, int(D[name]), **opt)

# %%
_t = time.time()
R_DG, R_MB = M.READINGS["D_g +30 %"], M.READINGS["membrane gas to the bubbles"]
R_ZD = "exp(-0.55 z/D_T)"


def k_profile_rates():
    q = M.solve(C(0.20, 10, 0.0, 0.9), replace(BASE, factors=tuple((k, 1.1) for k in ("k1", "k2", "k3", "k4", "k5"))))
    e = q["U"][0, 0, 8:16]
    return dict(o2_first_unstaged=100 * e[M.O] / e.sum())


def row_main(**kw):
    """The nine-condition claims with a defect, and the claims over all readings with that run among them."""
    g = k_head(**kw)
    w = k_worst(dict(n2_min=g["c4_n2_min"], air_max=g["c5_air_max"], step_max=g["c6_step_max"]))
    return {**g, **w, "fine_step_max": g["c6_step_max"]}


ROWS = [  # (defect or competing reading, what is rerun)
    ("zero-gradient outlet instead of the tank value, coupled solve alone", lambda: k_routes("zero gradient")),
    ("gas made by reaction left out, coupled solve alone", lambda: k_grid(bed_reading=replace(BASE, mole_change=False))),
    ("equal cells instead of stretched ones", lambda: k_grid(stretch=0.0)),
    ("the other basis: distributor gas kept at 9 % O2", lambda: {**row_main(feed=KEPT), **k_75(KEPT)}),
    ("total oxygen fixed where the other basis lets it vary", lambda: k_basis("fixed totals")),
    ("the other basis, one phase, x_m from 5 %", lambda: k_one(feed=KEPT, x_m=M.X_M[1:])),
    ("the other basis, causes, profile and number of tanks", lambda: {**k_cause(feed=KEPT), **k_profile(feed=KEPT, second=0.09), **k_tanks(KEPT)}),
    ("the other basis, one other feed", lambda: k_feeds(FEEDS[:1], feed=KEPT)[0]),
    ("feed 20/12 of the 250 C row computed at 275 C (rows that gain somewhere)", lambda: k_feeds((FEEDS[1], FEEDS[6]))[0]),
    ("feed with 19 % O2 instead of 9 %", lambda: row_main(xO=0.19)),
    ("half of the oxygen consumed instead of none", lambda: k_cause(use=0.5)),
    ("factor step left in (f 0.8 staged against 0.9 not staged)", lambda: k_cross(f_staged=0.8)),
    ("the same step left in, equal bubble sizes and gas properties", lambda: {**k_sizes(0.8), **k_props(0.8)}),
    ("competing reading: all bubble closures at u_tot, bubble diameters", lambda: k_ratio(R_TOT)),
    ("equal bubble sizes not enforced (closures at the local velocity)", lambda: k_cross_utot(BASE)),
    ("no DME formation", lambda: {**k_head(NO_DME), **k_one(NO_DME, root=True)}),
    ("one phase with 20 % more catalyst", lambda: k_one_cause(1.2)),
    ("one phase with 0.2 of the catalyst mass of the test condition instead of the full mass", lambda: k_one_full(mass=0.2)),
    ("one phase: catalyst mass set for an unstaged conversion of 80 % instead of 84 %", lambda: k_one_full(target=0.80)),
    ("competing reading: membrane gas to the bubbles", lambda: k_head(R_MB)),
    ("sensitivity: D_g 30 % higher", lambda: {**k_split(R_DG), **k_split(replace(R_TOT, D_g=R_DG.D_g), "_utot"), **k_steps(R_DG)}),
    ("30 % of the gas staged instead of 40 %", lambda: k_feed(0.3)),
    ("Fig. 10 read at f 1 for the staging", lambda: k_fig10(f_curves=1.0)),
    ("conversion of Fig. 5 read instead of the yield", lambda: k_measured("X_pct")),
    ("curves at f 0.8 read instead of the plug-flow curves of Fig. 10", lambda: k_drawn_gap("0.8")),
    ("Fig. 10 step read from f 0.9 to 1", lambda: k_fig10(step=(0.9, 1.0))),
    ("bed height left out of the abscissa of Fig. 10", lambda: k_fit(use_height=False)),
    ("x_m ignored in the refit (9 % in both)", lambda: k_refit(rich=0.09)),
    ("refit with air where 9 %, 5 % and nitrogen are meant", lambda: k_refit(nine=0.21, low=dict.fromkeys(LOW, REFIT["baseline"]["step"][0.21]), low_tot=dict.fromkeys(LOW, REFIT["u_tot"]["step"][0.21]))),
    ("competing reading in the refit: closures at u_tot", lambda: k_refit(use="u_tot")),
    ("no water term in the plug-flow kinetics", lambda: k_pfr(PFR_NW)),
    ("rates of all five reactions 10 % higher, unstaged feed", lambda: k_profile_rates()),
    ("k_CO 2.5 times the printed value", lambda: k_co(M.scores(DATA, replace(BASE, factors=(("k2", 2.5),)), high=False))),
    ("k_CO 2.5 times the printed value, Figs. 8 and 9", lambda: k_co89((("k2", 2.5),))),
    ("water term 1.5 times the printed one, one phase in tanks", lambda: k_pfr_tanks((("KW", 1.5),))),
    ("competing reading: exponent 0.55 z/D_T", lambda: k_scores(R_ZD)),
    ("k_CO 0.8 times the printed value", lambda: k_co(M.scores(DATA, replace(BASE, factors=(("k2", 0.8),)), high=False))),
    ("Fig. 9 read at f 1 instead of 0.9", lambda: k_same(f9=1.0)),
    ("Fig. 10 read at f 1 instead of 0.9 and 0.8", lambda: k_same(f10=("1.0", "1.0"))),
    ("selectivity 90.85 in row 40/40/20", lambda: k_table2(S_row6=90.85)),
    ("yield 85.94 in row 40/40/20", lambda: k_table2(Y_row6=85.94)),
    ("row 40/40/20 counted among the others, S 90.0 in it", lambda: k_table2(S_row6=90.0, among_others=True)),
    ("row 33/33/33 of Table 2 left out", lambda: k_table2(first=1)),
    ("unstaged yield of Fig. 5 read at 10 u_mf instead of 8", lambda: k_t2_below(N=10)),
    ("Fig. 5 read at 8 u_mf for the 20 % points", lambda: k_f20(N=8)),
    ("20/12 % feed at 275 C instead of 250 C, overall velocity", lambda: k_feeds_utot(275.0)),
    ("air through the bundles", lambda: k_splits(SPLITS[0.21])),
    ("viscosity of cold gas (1.76e-5 Pa s)", lambda: k_umf(1.76e-5)),
    ("particles up to 1 mm, outside the sieve range", lambda: k_umf(sizes=(75e-6, 112.5e-6, 1e-3))),
    ("one HCHO per DME oxidised", lambda: k_atoms(1.0)),
    ("rate constants at 250 C", lambda: k_order(523.15)),
    ("diffusivity by the 1966 table at 250 C", lambda: k_dg(523.15)),
]
claims.define_rows([r for r, _ in ROWS])
BREAK = []
for row, run in ROWS:
    for name, x in run().items():
        if name in claims.metrics:
            BREAK.append((row, name, float(x), claims.breaks(row, name, int(x) if name in COUNTS else float(x))))
TIMES["break table"] = time.time() - _t

# %%
print(f"{'injected defect or competing reading':<78s} {'failed':>6}  examples (claim: value with the defect)")
for r, _ in ROWS:
    hit = [(m, x) for q, m, x, c in BREAK if q == r and c]
    print(f"{r:<78s} {len(hit):6d}  " + "; ".join(f"{m}: {x:.4g}" for m, x in hit[:3]))
_open = sorted(set(claims.metrics) - {m for _, m, _, c in BREAK if c})
print(f"\n{len(ROWS)} rows, {len(claims.metrics)} claims; claims that no row fails: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the authors staged air, or 9 % O2, or any other $x_m$. That staging the oxygen lowers the
# yield in the real reactor, or that the experiments are wrong: the paper reports a gain in low beds. That nitrogen staging is a safe or
# practical design. That the smaller bubbles are not real: the residence time tests of part 1 point the same way,
# although they "cannot discriminate between effects on back-mixing or on bubble-to-emulsion phase mass transfer rates" (p. 5963). That the factors were fitted
# wrongly; the paper's own curves return them. That the simulations of the paper used other constants: the drawn curves are
# not reproduced by the printed ones, and the figures cannot show why.

# %% [markdown]
# ## What pymrm adds
#
# The paper solves this model already; the balances, closures and kinetics are its own. pymrm contributes the solver and the checks: the tanks as a
# first-order upwind operator, one Newton system for both phases and all tanks, and many operating conditions in the same system. That makes it
# cheap to vary the input the paper does not print. The sweep over $x_m$, the removal of single causes, the one-phase comparison for different membrane
# gases (the paper draws plug-flow curves without bubbles at 0 and 40 % permeation in Fig. 10) and the plug-flow limit of the two-phase model are additions of this page.

# %% [markdown]
# ## Reuse
#
# - **State the composition of a staged gas.** `Conditions(H, N, F, f, xm)` keeps the total feed fixed and rebalances the distributor gas; `xm_M`
#   puts methanol in the membrane gas.
# - **Compare staging at one bubble diameter factor** (`f` equal in both runs) before attributing a gain to the feed; `sweep` does this for any list `x_m` of values up to `xO/F`; `factor_steps` does it for a membrane gas with 9 % O2 only. Then repeat it with
#   the overall velocity in the bubble diameter formula (`Reading(velocity="d_b total")`), or in the diameter and rise formulas (`velocity="total"`): a correlation that contains the gas velocity changes the bubbles when the local velocity goes into it and the feed is staged.
# - **State the basis.** With `feed="distributor kept"` the distributor oxygen fraction is held and the total oxygen varies. At the paper's 17/9 feed
#   the order of nitrogen and air then reverses; with more oxygen per methanol it need not, so run both cases.
# - **Many cases at once:** give `Conditions` arrays; `solve` puts them in one Newton system. One case that does not converge stops the whole set. That does not show that it has no solution: run it alone with `march_tanks(c, r)`, with the same reading `r`.
# - **Oxygen near zero:** keep `step` of `Bed.solve` far below the smallest oxygen flow. It sets `eps_jac` of `NumJac`, so a value that you give there is overwritten. `solve` restarts with a step of 1e-9 and continues in `oxygen_use`; if that fails, try `Bed(20, 5, 1).solve(c, r, step=1e-10)`.
# - **Do not take the CO selectivity of the printed kinetics as calibrated** for this reactor: the drawn curves in Fig. 11a lie above it by a factor of more than two.
# - **Other kinetics:** change `NU`, `constants` and `rates` in `model.py`, for the same eight species. `Reading.nu` writes the formaldehyde made per DME oxidised into the
#   fifth row of `NU`: keep that reaction there and add others below it, or override `Reading.nu` in a subclass. With fewer than five reactions the code stops unless you override it. An override must also multiply the O2 column by `self.oxygen_use`, as the original does; otherwise that switch has no effect and gives no warning.
# - **Related pages:** `E2.1` and `E2.2` (two-phase beds with one first-order reaction and no side feed), `E1.1` (flow split), `E1.4`
#   (exchange coefficient), `E2.4` (dispersion in both phases), `H1.5` (removal through a wall), `C1.3` (a redox rate law; the law here is of
#   the adsorption type).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

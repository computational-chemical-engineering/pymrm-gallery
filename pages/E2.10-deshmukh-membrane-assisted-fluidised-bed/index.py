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
# description: "Part of the gas of a bubbling bed enters through membranes. The page solves the printed two-phase model and asks what the place of the gas and of the oxygen do to the formaldehyde yield, apart from the smaller bubbles."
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
# a one-dimensional two-phase model. This page solves the printed model, bubbles and emulsion with eight
# species each and gas made by reaction, as one coupled system. It compares the result with the paper's drawn
# curves and measured points (digitised), and asks what the staged feed itself does to the yield, at one
# bubble size, as a function of the oxygen fraction of the membrane gas. The answer stands in bold at the
# start of the Results.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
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
import io
import math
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


def outward(lo, hi, digits=1):
    """A range rounded outward, so that the unrounded values lie inside the printed one."""
    p = 10**digits
    return f"{math.floor(lo * p) / p:.{digits}f} to {math.ceil(hi * p) / p:.{digits}f}"


# %% [markdown]
# ## Background
#
# Methanol is oxidised to formaldehyde over an iron-molybdate catalyst, and formaldehyde further to carbon
# monoxide. The mixture can explode, which limits the feed. The authors propose to add oxygen along the bed
# through membranes: the local oxygen fraction is then lower and the reactor can run "outside the flammability
# limits" (part 2, p. 5966). **Safety is their reason to stage the oxygen.** The bed also stays isothermal.
#
# In a laboratory bed of 5 cm by 5 cm they vary the velocity, the bed height and the part $F$ of the gas that
# enters through the membranes (the permeation fraction, 0 to 50 %). With 40 % through the membranes the
# conversion is higher in low beds; at 0.25 m the effect "becomes negligible" (p. 5971). They name two causes:
# the longer residence time of methanol, because less gas enters below, and smaller bubbles (p. 5970). In
# their model the second cause is one fitted number, the bubble diameter factor $f_{db}$: 0.9 without and 0.8
# with 40 % permeation (p. 5974).
#
# Two things therefore change together between the two fits: where the gas enters, and the size of the
# bubbles. This page changes them one at a time. It also varies one input that the paper does not print: **the
# oxygen fraction $x_m$ of the gas that goes through the membranes.** The paper calls this gas "air" (pp. 5966,
# 5971), "oxygen and nitrogen" (p. 5967) and "Air/Nitrogen" (Fig. 7, p. 5972).

# %% [markdown]
# ## The published model
#
# The bubble phase is a series of $N_b = 20$ stirred tanks, the emulsion a series of $N_e = 5$ (p. 5972).
# Reaction takes place in the emulsion. Part 2, Table 3 (p. 5971) gives for compartment $n$, here divided by the
# cross section $A_T$:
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
# - gas viscosity (Sutherland's law for N2) and diffusivity (CH3OH in N2, method of Fuller), both with handbook
#   constants, printed below; density of the ideal gas; $d_p$ = 112.5 µm, the middle of the sieve range; $P$ = 1 atm
#   ("near atmospheric", p. 5967);
# - $u_{tot}$ per unit $u/u_{mf}$, inferred from the time axis of Fig. 10 (below);
# - **$x_m$: varied from nitrogen (0) to air (0.21), and not assigned to the paper;**
# - closures evaluated at the centre of each compartment and at the local gas velocity; $H_f$ at the mean
#   velocity $u_{tot}(1-F/2)$; catalyst spread evenly; if $\chi<0$ the bubbles hand gas to the emulsion;
# - DME + O2 → 2 HCHO + H2O for $R_{DME\to HCHO}$, whose stoichiometry is not printed; selectivities on carbon;
# - nine conditions for the main result: packed heights 0.15, 0.20 and 0.25 m at 6, 8 and 10 $u_{mf}$ (the paper's
#   Fig. 5 has eight of them), and $f_{db}$ = 0.9;
# - all thresholds of the verdicts.
#
# **Printed steps that can be read in more than one way.** The exponents $0.55z/(H_{mf}D_T)$ and $0.275/D_T$ are not
# dimensionless; the inlet bubble flow has one formula in part 2 (Table 3) and another in part 1 (Table 2); the velocity in the
# closures is not defined; $d_{b0}$ can exceed $D_T$. The baseline takes every formula as printed, in SI units.
# The main result is repeated under sixteen readings, which include changes of $D_g$, $d_p$ and $u$.

# %%
T_K = 548.15
mu_n2 = 1.663e-5 * (T_K / 273.0) ** 1.5 * (273.0 + 107.0) / (T_K + 107.0)          # Sutherland, N2: 1.663e-5 Pa s at 273 K, S = 107 K
v_M, v_N2 = 15.9 + 4 * 2.31 + 6.11, 18.5                                             # Fuller diffusion volumes of CH3OH and N2
D_fuller = 1e-4 * 0.00143 * T_K**1.75 / (math.sqrt(2 / (1 / 32.04 + 1 / 28.01)) * (v_M ** (1 / 3) + v_N2 ** (1 / 3)) ** 2)
rho = 101325.0 * (0.17 * 32.04 + 0.09 * 32.0 + 0.74 * 28.01) * 1e-3 / (M.GAS_R * T_K)
print(f"viscosity {mu_n2:.3e} Pa s (used {BASE.mu:.3g}); diffusivity {D_fuller:.3e} m2/s (used {BASE.D_g:.3g}); density {rho:.4f} kg/m3 (used {BASE.rho_g:.3g})")
print("constants at 275 C:", ", ".join(f"{k} {v:.4g}" for k, v in M.constants().items()))


def k_order(T=T_K):
    return dict(o2_order_9=float(M.oxygen_order(0.09, T)), o2_order_2=float(M.oxygen_order(0.02, T)))


def k_umf(r=BASE):
    h = M.Hydrodynamics(C(0.20, 10, 0.0, 0.9), r)
    return dict(c17_u_ratio=float(h.u_tot[0] / h.u_mf))


D.update(k_order())
D.update(k_umf())
say("The printed law has a local order in oxygen of <<a:.2f>> at 9 % O2 and <<b:.2f>> at 2 % (the paper: \"almost zero order under the reaction conditions investigated\", p. 5973).",
    a=D["o2_order_9"], b=D["o2_order_2"])
say("**Velocity.** The paper equates 10 $u_{mf}$ at room temperature with 18 $u_{mf}$ at reactor temperature (p. 5967). The ratio 1.8 is the thermal expansion of the gas "
    "(<<e:.2f>> from 20 to 275 °C) and leaves $u_{mf}$ unchanged. By the paper's own correlation $u_{mf}$ falls with temperature, because the hot gas is more viscous, and the same velocity is <<r:.0f>> $u_{mf}$ at 275 °C.",
    e=T_K / 293.15, r=D["c17_u_ratio"])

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
# Both numbers are inferred. The page uses this velocity throughout.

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


D.update(k_table2())
say("**Table 2, seven splits of the membrane gas over three bundles (printed).** Selectivity times conversion gives the yield within <<o:.4f>> points in six rows. In the row 40/40/20 it misses by "
    "<<a:.2f>> points; a selectivity of <<s:.2f>> instead of the printed 91.42 repairs the row and also brings its sum of selectivities below 100 %. The CO selectivity rises with conversion on one line "
    "(r = <<r:.3f>>), whatever the split.", o=D["c15_others"], a=D["c15_row6"], s=D["t2_S_from_Y"], r=D["t2_r"])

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
# with a step of $10^{-9}$, following the oxygen consumption up from zero (counted below). Every solve checks `success`, $0<X<1$,
# O2 ≥ 0, $H_f>H_{mf}$ and the carbon and oxygen balances.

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
# Before the first result, the page's functions must reproduce a table of values computed by another script (numpy and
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


SWEEP = {"baseline: closures as printed, SI": M.sweep()}
FIVE = [(0.15, 10), (0.20, 10), (0.25, 10), (0.25, 8), (0.25, 6)]
CROSS = M.crossings()
FIT = M.fit_drawn(DATA["fig10"], DATA["fig5"])
PFR = M.pfr_match(DATA["fig10"])
PFR_NW = M.pfr_match(DATA["fig10"], (("KW", 0.0),))
REFIT = {}
_a = M.Refit(DATA["fig5"], 0.0)
REFIT["baseline"] = dict(f0=_a.best(), step={v: M.refit_step(_a, M.Refit(DATA["fig5"], 0.4, x_m=v)) for v in (0.075, 0.09, 0.15, 0.21)})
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
    s = SWEEP["baseline: closures as printed, SI"]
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
    s = SWEEP["baseline: closures as printed, SI"] if r is BASE and not kw else M.sweep(r, **kw)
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
    return dict(cause_no_dme_min=(air["no DME"][:, 0] / p).min(), cause_no_dme_max=(air["no DME"][:, 0] / p).max(),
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


for _k in (k_head, k_cross, k_profile, k_steps, k_feed):
    D.update(_k())
D.update(k_cause(keep=True))
MESSAGE = ("In the printed model, at fixed total feed (17/9 % CH3OH/O2), 40 % of the gas staged and one bubble size, staging nitrogen raises the formaldehyde yield by "
           f"{outward(D['c4_n2_min'], D['gain_n2_max'])} points over nine conditions. Staging oxygen lowers it, the more the larger its share: the gain changes sign at "
           f"{outward(100 * D['xm_even_min'], 100 * D['xm_even_max'])} % oxygen in the membrane gas, and air loses {outward(-D['c5_air_max'], -D['gain_air_min'])} points, because the lower emulsion "
           "runs out of oxygen. The gain the paper reports goes with smaller bubbles: its fitted step f 0.9 to 0.8 is worth "
           f"{outward(D['step_Y_min'], D['step_Y_max'])} points of yield. The membrane gas's oxygen fraction is not printed. The authors stage oxygen for safety "
           f"(p. 5966): the nitrogen case puts {D['feed_o2_n2']:.0f} % oxygen with {D['feed_ch3oh_n2']:.0f} % methanol at the distributor.")
assert len(MESSAGE.split()) <= 130, len(MESSAGE.split())
display(Markdown(f"**{MESSAGE}**"))
say("This is a statement about the printed model, not about the reactor: no experiment in the paper separates staging the gas from staging the oxygen. A mixture that rich at the distributor is what the authors want to avoid, "
    "so the nitrogen case is a comparison and not a proposal.")
TIMES["main result"] = time.time() - _t

# %% [markdown]
# ### Staging at one bubble size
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
s_ = SWEEP["baseline: closures as printed, SI"]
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
    "The gas transfer $\\chi$ from emulsion to bubbles stays positive in all these cases (smallest value <<c:.2f>>), so the page's rule for negative $\\chi$ is not used.".replace("<<u>>", outward(D["gain_uniform_min"], D["gain_uniform_max"])),
    m=D["fine_step_max"], c=SF_["chi_min"])

# %% [markdown]
# ### What causes the loss
#
# Three candidate causes are removed one at a time, each in its own run at all nine conditions: the formation of dimethyl ether
# ($k_{DME}=0$); the reaction order in oxygen (the oxygen term of all rates is held at its value for 9 % O2 as long as more than a trace, $10^{-5}$, is
# left); and the consumption of oxygen (the rates as printed, but the reactions use no oxygen; a hypothetical run without an
# oxygen balance). Each run is compared with the unstaged feed under the same change.

# %%
print("change of the yield with staged air, points        " + "".join(f"{H:.2f}/{N:<3d} " for H, N in M.NINE))
for lab, txt in (("printed", "printed model"), ("no DME", "no DME formation"), ("no order", "no order in oxygen above a trace"), ("no use", "oxygen not consumed")):
    print(f"  {txt:<48s}" + "".join(f"{v:7.1f}  " for v in CAUSE[lab]["dY"][:, 0]))
assert D["cause_no_dme_min"] > 0.5 and D["cause_no_order_min"] > 0.5 and D["cause_no_use_min"] > 0
say("**The loss is a shortage of oxygen in the lower emulsion.** Without DME formation <<a:.0f>> to <<b:.0f>> % of the loss stays, and without an order in oxygen <<c:.0f>> to <<d:.0f>> %. If the reactions consume no oxygen the loss is gone, "
    "although the distributor gas still has only 1 % O2: air then gains <<e>> points. At 0.20 m and 10 $u_{mf}$ the first emulsion tank holds <<o:.3f>> % O2 and <<m:.1f>> % CH3OH with staged air, against <<p:.1f>> % O2 without staging. "
    "The reaction there can go no faster than oxygen arrives.".replace("<<e>>", outward(D["cause_no_use_min"], D["cause_no_use_max"])),
    a=100 * D["cause_no_dme_min"], b=100 * D["cause_no_dme_max"], c=100 * D["cause_no_order_min"], d=100 * D["cause_no_order_max"],
    o=D["o2_first_air"], m=D["ch3oh_first_air"], p=D["o2_first_unstaged"])
say("DME is a companion effect. At this condition, from 9 % O2 to air in the membranes, its selectivity rises by <<r:.1f>> points while the CO selectivity changes by less than <<c:.1f>> points. The last agrees with the paper's remark that oxygen distribution "
    "should have little effect on the product selectivities, \"since the reaction order in oxygen is identical for both reactions\" (p. 5971).", r=D["c8_dme_rise"], c=0.2)
assert D["c8_co_change"] < 0.2


# %% [markdown]
# ### Without bubbles
#
# The same feeds and kinetics in one gas phase of 20 tanks, with the catalyst mass scaled so that the unstaged feed reaches 84 %
# conversion. There are no bubbles, no exchange and no hydrodynamic closures.

# %%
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


D.update(k_one(root=True))
D.update(k_one_cause())
say("Nitrogen gives <<a:+.1f>> points, a membrane gas with 9 % O2 <<b:+.1f>>, air <<c:+.1f>>, and the sign changes at <<d:.1f>> % O2. **So the direction does not rest on the bubble closures; the size does.** "
    "With this smaller catalyst mass the causes weigh differently: with staged air <<e:+.1f>> points remain without DME formation, <<f:+.1f>> without the order in oxygen and <<g:+.1f>> without oxygen consumption, so here a slower reaction at low oxygen "
    "and the shortage both count.", a=D["one_n2"], b=D["one_uniform"], c=D["one_air"], d=100 * D["one_xm_even"], e=D["one_no_dme"], f=D["one_no_order"], g=D["one_no_use"])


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


R_TOT = M.READINGS["bubble closures at u_tot"]
D.update(k_split())
D.update(k_split(R_TOT, "_utot"))
D = {k: v for k, v in D.items() if k not in ("split_total_min", "split_total_max")}      # the same numbers as c4_n2_min, gain_n2_max
say("The place of the gas alone changes the yield by <<a>> points, the richer distributor gas by a further <<b>>. **The gain of nitrogen comes from the composition; the place of the gas has either sign.**"
    .replace("<<a>>", outward(D["split_place_min"], D["split_place_max"])).replace("<<b>>", outward(D["split_comp_min"], D["split_comp_max"])))
say("The lower gas velocity in the lower bed acts mostly through the bubble closures. If they are evaluated at the total velocity instead of the local one (one of the readings), the place of the gas costs <<a>> points and "
    "nitrogen keeps a gain of <<b>>.".replace("<<a>>", outward(-D["split_utot_place_max"], -D["split_utot_place_min"])).replace("<<b>>", outward(D["split_utot_total_min"], D["split_utot_total_max"], 2)))

# %% [markdown]
# ### Sixteen readings, other feeds and temperatures

# %%
_t = time.time()
for lab, r in M.READINGS.items():
    if lab not in SWEEP:
        SWEEP[lab] = M.sweep(r)
HEAD = {lab: M.headline(s) for lab, s in SWEEP.items()}
print(f"{'reading':<36s} nitrogen, points     9 % O2, points      air, points         largest step in x_m")
for lab, g in HEAD.items():
    print(f"{lab:<36s} {g['n2_min']:+6.2f} to {g['n2_max']:+5.2f}   {g['uni_min']:+6.2f} to {g['uni_max']:+5.2f}   {g['air_min']:+7.2f} to {g['air_max']:+7.2f}   {g['step_max']:+6.2f}")


def k_worst(extra=None):
    """C4 to C6 over all readings; ``extra`` adds the result of one more run (a defect)."""
    h = list(HEAD.values()) + ([extra] if extra else [])
    return dict(c4_worst=min(g["n2_min"] for g in h), c5_worst=max(g["air_max"] for g in h), c6_worst=max(g["step_max"] for g in h))


D.update(k_worst())
say("At all nine conditions under all sixteen readings nitrogen raises the yield (smallest gain <<a:.2f>> points), air lowers it (smallest loss <<b:.1f>> points) and the yield falls with $x_m$ (largest step <<c:.2f>> points). The verdict thresholds are CHOSEN: "
    "gain above 0, loss above 5 points, every step below 0. The sign for a membrane gas with 9 % O2 depends on the reading.", a=D["c4_worst"], b=-D["c5_worst"], c=D["c6_worst"])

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
say("Feeds and temperatures of the paper's Figs. 2 to 4 and similar ones: the yield falls with $x_m$ in all <<n:d>> rows (largest step <<a:.2f>> points) and nitrogen gains in every row (at least <<b:.2f>> points). But the loss with the richest membrane gas is not general: in <<k:d>> of the rows "
    "it still gains at some condition. The loss is largest in the rows with the least oxygen per methanol, such as 17/9.",
    n=_n, a=D["feeds_step_max"], b=D["feeds_n2_min"], k=D["feeds_rich_gain"])
TIMES["readings and feeds"] = time.time() - _t

# %% [markdown]
# ### The bubble factor: staging and smaller bubbles apart
#
# Fig. 10 of the paper draws model curves for several factors at both permeation ratios. Its own markers at $f_{db}$ = 0.8 therefore
# show what staging adds at one bubble size (DIGITISED; the bed height of these curves, 0.25 m, is inferred).

# %%
def k_fig10(f_curves=0.8, step=(0.9, 0.8)):
    g = fig10_split(f_curves, step)
    return dict(c9_gain_max=max(v[0] for v in g.values()), c9_step_min=min(v[1] for v in g.values()), c9_gain_min=min(v[0] for v in g.values()))


D.update(k_fig10())
_s = M.factor_steps(pairs=[(0.25, N) for N in (10, 8, 6)])["X"]
print("points of conversion at 0.25 m          staging 40 % at f 0.8       step f 0.9 -> 0.8, not staged")
print("  u/u_mf                              drawn (Fig. 10)  computed    drawn (Fig. 10)  computed")
for i, (N, g) in enumerate(fig10_split().items()):
    print(f"  {N:4d}                                  {g[0]:+6.2f}      {_s['staged_08'][i]:+6.2f}          {g[1]:+6.2f}      {_s['step'][i]:+6.2f}")
say("In the paper's own curves staging at one bubble size adds no conversion at these three velocities (at most <<a:.1f>> points), and the step in the factor adds <<b:.1f>> points or more. Over the page's nine conditions the step 0.9 to 0.8 is worth <<x>> points of conversion and "
    "<<y>> points of yield. The computed staging effect uses $x_m$ = 9 %.".replace("<<x>>", outward(D["step_X_min"], D["step_X_max"])).replace("<<y>>", outward(D["step_Y_min"], D["step_Y_max"])),
    a=D["c9_gain_max"], b=D["c9_step_min"])

_t = time.time()


def k_fit(**kw):
    f = M.fit_drawn(DATA["fig10"], DATA["fig5"], **kw) if kw else FIT
    return dict(c10_f0=f["ls", 0.0], c10_f40=f["ls", 0.4], c10_step=f["step"], c10_se=f["se"])


D.update(k_fit())
_f20, _f30 = (M.fit_drawn(DATA["fig10"], DATA["fig5"], height=h) for h in (0.20, 0.30))
say("**The paper's fit follows from its own curves (DIGITISED).** Least squares on the measured conversions of Fig. 5, with the curves of Fig. 10 interpolated linearly in the factor, gives <<a:.3f>> without and <<b:.3f>> with 40 % staging, which round to the printed 0.9 and 0.8. "
    "Paired over the eight conditions the step is <<s:.3f>> ± <<e:.3f>>. This rests on the inferred bed height of the curves: 0.20 m would give <<c:.2f>> and <<d:.2f>>, and 0.30 m <<g:.2f>> and <<h:.2f>>.",
    a=D["c10_f0"], b=D["c10_f40"], s=D["c10_step"], e=D["c10_se"], c=_f20["ls", 0.0], d=_f20["ls", 0.4], g=_f30["ls", 0.0], h=_f30["ls", 0.4])

FOUR = {"baseline": "baseline: closures as printed, SI", "z/D_T": "exp(-0.55 z/D_T)", "u_br0 delta_b0": "u_b0 = u_br0 delta_b0 (part 1)", "u_tot": "bubble closures at u_tot"}
for lab, name in list(FOUR.items())[1:]:
    _a = M.Refit(DATA["fig5"], 0.0, M.READINGS[name])
    REFIT[lab] = dict(f0=_a.best(), step={v: M.refit_step(_a, M.Refit(DATA["fig5"], 0.4, M.READINGS[name], v)) for v in (0.09, 0.21)})
print("the same fit in the page's model: factor without staging, and the change of the factor at 40 % staging (paired jackknife error)")
for lab, v in REFIT.items():
    print(f"  {lab:<16s} f(0 %) {v['f0'][0]:.3f} (rms {v['f0'][1]:.2f} points)   " + "   ".join(f"x_m {100 * x:.1f} %: {a:+.3f} ± {e:.3f}" for x, (a, e) in v["step"].items()))


def k_refit(rich=0.21, readings=REFIT, use="baseline"):
    b = readings[use]
    return dict(c11_worst=max(v["step"][rich][0] - v["step"][0.09][0] for v in readings.values()), refit_f0=b["f0"][0], refit_step_9=b["step"][0.09][0], refit_step_21=b["step"][0.21][0])


D.update(k_refit())
say("**How much smaller the bubbles must be depends on $x_m$.** With the page's model the step that the measured conversions need is <<a:.2f>> at $x_m$ = 9 % and <<b:.2f>> with air. The printed step is -0.1. In the four readings tested, air needs a step at least <<c:.2f>> larger than 9 % O2.",
    a=D["refit_step_9"], b=D["refit_step_21"], c=-D["c11_worst"])
TIMES["refits"] = time.time() - _t

# %% [markdown]
# **What the paper says about $x_m$.** The words are quoted in the Background. If the bottom gas has "9-10%" O2 (p. 5967) and the total feed 9 %, the membrane gas at $F$ = 0.4 has
# 7.5 to 9 %. In the runs of Fig. 3 half of the gas is staged and the total feed has 10 % O2 (p. 5967), so the
# membrane gas has at most 20 %, less than air. These are bounds from an oxygen balance. The page assigns no value to the paper.
#
# ### The printed model against the paper's drawn curves
#
# Nothing is fitted here. Figs. 8 and 9 do not print the permeation ratio; the page takes 0 %, because the measured point in them is the
# 0 % run. Fig. 8 is scored at 2 and 4 emulsion tanks, which divide 20.

# %%
_t = time.time()
SCORE = {lab: M.scores(DATA, r) for lab, r in M.READINGS.items()}
KEYS = ("fig8", "fig9", "fig10_low", "fig10", "fig11")
print("rms difference in conversion, points (DIGITISED)   Fig. 8    Fig. 9   Fig. 10, N<=10   Fig. 10, all   Fig. 11   drawn/computed S_CO, Fig. 11a")
for lab, q in SCORE.items():
    print(f"  {lab:<46s}" + "".join(f"{q[k]:9.2f}" + "     " * (k.startswith('fig10')) for k in KEYS) + f"     {q['co_ratio'].min():.2f} to {q['co_ratio'].max():.2f}" + (f"   (no expanded bed at {q['no_bed']} of 53 points)" if q["no_bed"] else ""))
B0 = SCORE["baseline: closures as printed, SI"]


def k_scores(name="baseline: closures as printed, SI"):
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


for _k in (k_scores, k_co, k_pfr, k_same):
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
say("**Carbon monoxide.** The CO selectivity that Fig. 11a draws is <<a:.1f>> to <<b:.1f>> times the computed one over its four heights and the sixteen readings. It is not reproduced by the printed constants with any of these readings.", a=math.floor(10 * D["c13_ratio_min"]) / 10, b=math.ceil(10 * D["c13_ratio_max"]) / 10)
say("**Kinetics alone.** The curve \"PFR, $f_{db}$ = 0\" of Fig. 10a contains no bubbles. The printed kinetics in plug flow miss its nine markers by <<a:.1f>> points (rms) even at the best catalyst-to-flow ratio (<<b:.2f>> times the page's): the drawn curve is not reproduced by the printed "
    "constants with any ratio from 0.05 to 2.7 times the page's. Without the water term ($K_{H2O}=0$) the difference is <<c:.1f>> points at a ratio of <<d:.2f>>. That is an observation, not an explanation.", a=D["c12_rms"], b=D["c12_scale"], c=PFR_NW[1], d=PFR_NW[0])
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
# Two routes that share nothing of the discretisation or of the linear algebra with the coupled solve: the same tanks solved one after the other, and the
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
say("**Identities.** Carbon and oxygen close within $10^{-10}$ (here <<a:.0e>>) in every solve of the sweeps. This holds by construction once Newton has converged and tests the coding only. <<r:d>> solves needed a restart.", a=D["c18_atoms"], r=len(M.RESTARTS))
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
    c16_spread=Bd("points of X over seven splits, x_m 9 %, largest of sixteen readings", max=0.3),
    c17_u_ratio=Bd("10 u_mf (room) over the printed u_mf at 548 K", min=25.0),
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
KEPT = "distributor kept"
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
    ("distributor gas kept at 9 % O2 whatever the membranes add", lambda: row_main(feed=KEPT)),
    ("the same defect, one phase, x_m from 5 %", lambda: k_one(feed=KEPT, x_m=M.X_M[1:])),
    ("the same defect, causes and profile", lambda: {**k_cause(feed=KEPT), **k_profile(feed=KEPT, second=0.09)}),
    ("the same defect, one other feed", lambda: k_feeds(FEEDS[:1], feed=KEPT)[0]),
    ("feed 20/12 of the 250 C row computed at 275 C (rows that gain somewhere)", lambda: k_feeds((FEEDS[1], FEEDS[6]))[0]),
    ("feed with 19 % O2 instead of 9 %", lambda: row_main(xO=0.19)),
    ("half of the oxygen consumed instead of none", lambda: k_cause(use=0.5)),
    ("factor step left in (f 0.8 staged against 0.9 not staged)", lambda: k_cross(f_staged=0.8)),
    ("no DME formation", lambda: {**k_head(NO_DME), **k_one(NO_DME, root=True)}),
    ("one phase with 20 % more catalyst", lambda: k_one_cause(1.2)),
    ("competing reading: membrane gas to the bubbles", lambda: k_head(R_MB)),
    ("D_g 30 % higher", lambda: {**k_split(R_DG), **k_split(replace(R_TOT, D_g=R_DG.D_g), "_utot"), **k_steps(R_DG)}),
    ("30 % of the gas staged instead of 40 %", lambda: k_feed(0.3)),
    ("Fig. 10 read at f 1 for the staging", lambda: k_fig10(f_curves=1.0)),
    ("Fig. 10 step read from f 0.9 to 1", lambda: k_fig10(step=(0.9, 1.0))),
    ("bed height left out of the abscissa of Fig. 10", lambda: k_fit(use_height=False)),
    ("x_m ignored in the refit (9 % in both)", lambda: k_refit(rich=0.09)),
    ("competing reading in the refit: closures at u_tot", lambda: k_refit(use="u_tot")),
    ("no water term in the plug-flow kinetics", lambda: k_pfr(PFR_NW)),
    ("rates of all five reactions 10 % higher, unstaged feed", lambda: k_profile_rates()),
    ("k_CO 2.5 times the printed value", lambda: k_co(M.scores(DATA, replace(BASE, factors=(("k2", 2.5),)), high=False))),
    ("competing reading: exponent 0.55 z/D_T", lambda: k_scores(R_ZD)),
    ("k_CO 0.8 times the printed value", lambda: k_co(M.scores(DATA, replace(BASE, factors=(("k2", 0.8),)), high=False))),
    ("Fig. 9 read at f 1 instead of 0.9", lambda: k_same(f9=1.0)),
    ("Fig. 10 read at f 1 instead of 0.9 and 0.8", lambda: k_same(f10=("1.0", "1.0"))),
    ("selectivity 90.85 in row 40/40/20", lambda: k_table2(S_row6=90.85)),
    ("yield 85.94 in row 40/40/20", lambda: k_table2(Y_row6=85.94)),
    ("row 40/40/20 counted among the others, S 90.0 in it", lambda: k_table2(S_row6=90.0, among_others=True)),
    ("row 33/33/33 of Table 2 left out", lambda: k_table2(first=1)),
    ("air through the bundles", lambda: k_splits(SPLITS[0.21])),
    ("viscosity of cold gas (1.76e-5 Pa s)", lambda: k_umf(replace(BASE, mu=1.76e-5))),
    ("one HCHO per DME oxidised", lambda: k_atoms(1.0)),
    ("rate constants at 250 C", lambda: k_order(523.15)),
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
# yield in the real reactor, or that the experiments are wrong: they show a gain in low beds. That nitrogen staging is a safe or
# practical design. That the smaller bubbles are not real: the tracer tests of part 1 point the same way. That the factors were fitted
# wrongly; the paper's own curves return them. That the simulations of the paper used other constants: the drawn curves are
# not reproduced by the printed ones, and the figures cannot show why.

# %% [markdown]
# ## What pymrm adds
#
# The paper solves this model already; the balances, closures and kinetics are its own. pymrm contributes the solver and the checks: the tanks as a
# first-order upwind operator, one Newton system for both phases and all tanks, and many operating conditions in the same system. That makes it
# cheap to vary the input the paper does not print. The sweep over $x_m$, the removal of single causes, the one-phase comparison and the plug-flow
# limit are additions of this page.

# %% [markdown]
# ## Reuse
#
# - **State the composition of a staged gas.** `Conditions(H, N, F, f, xm)` keeps the total feed fixed and rebalances the distributor gas; `xm_M`
#   puts methanol in the membrane gas.
# - **Compare staging at one bubble size** (`f` equal in both runs) before attributing a gain to the feed. `sweep` and `factor_steps` do this.
# - **Many cases at once:** give `Conditions` arrays; `solve` puts them in one Newton system. A case without a solution stops the
#   whole set, so test a new corner of the parameter space on its own first.
# - **Oxygen near zero:** keep the step of `NumJac` far below the smallest oxygen flow (`eps_jac`), or continue in `oxygen_use`, as `solve` does.
# - **Do not take the CO selectivity of the printed kinetics as calibrated** for this reactor: the drawn curves in Fig. 11a lie above it by a factor of more than two.
# - **Other kinetics:** change `NU`, `constants` and `rates`; the balances take any number of reactions with the eight species.
# - **Related pages:** `E2.1` and `E2.2` (two-phase beds with one first-order reaction and no side feed), `E1.1` (flow split), `E1.4`
#   (exchange coefficient), `E2.4` (dispersion in both phases), `H1.5` (removal through a wall), `C1.3` (a redox rate law; the law here is of
#   the adsorption type).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

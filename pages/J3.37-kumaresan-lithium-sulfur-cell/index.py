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
# title: "Kumaresan, Mikhaylik and White (2008): a lithium-sulfur cell and the units of its precipitation constants"
# description: "In which unit the printed precipitation constants of a lithium-sulfur cell model return its printed results, and which solid volume its published curves correspond to."
# categories: [sec:J, struct:S4, struct:S10, struct:S7, tier:T2, data:tier4]
# date: 2027-01-01
# ---
#
# # Kumaresan, Mikhaylik and White (2008): a lithium-sulfur cell and the units of its precipitation constants
#
# **Catalog ID:** `J3.37` · **Structures:** `S4`, `S10`, `S7` · **Tier:** T2
#
# **To run the lithium-sulfur cell model of Kumaresan, Mikhaylik and White (2008), read the rate constants and
# solubility products of its four lithium salts (Table V) in mol/L, not in mol/m³.** At 0.394 A/m² and 298 K solid
# Li₂S then starts to form at 0.324 and the voltage has its dip at 0.409 Ah per g of sulfur, the two numbers that the
# paper prints; in the printed units the discharge stops at 0.22 Ah/g. Keep the printed molar volume of Li₂S,
# 2.768e-5 m³/mol, which is that of the solid. The published curves after the dip correspond to about 2.75 times that
# volume, so a run with the printed value does not return them: its second voltage plateau falls by 3.4 mV between 1.0
# and 1.5 Ah/g, the published one by 32 mV.
#
# A lithium-sulfur cell is a battery in which a lithium sheet dissolves as Li⁺ while, in a porous cathode, solid sulfur
# dissolves, is reduced in steps to ever shorter sulfur chains, and ends as solid lithium sulfide, Li₂S.
#
# **What to type in** (SI units; the digits are those of Table V, p. A579):
#
# | solid | $k$ | $K$ | molar volume, m³/mol |
# |---|---|---|---|
# | S₈ | 1.0 s⁻¹ | 19.0 mol m⁻³ | 1.239e-4 |
# | Li₂S₈ | 1e-10 m⁶ mol⁻² s⁻¹ | 3.809e10 mol³ m⁻⁹ | 1.361e-4 |
# | Li₂S₄ | 9.98e-11 m⁶ mol⁻² s⁻¹ | 1.126e10 mol³ m⁻⁹ | 7.415e-5 |
# | Li₂S₂ | 9.98e-10 m⁶ mol⁻² s⁻¹ | 5.1e6 mol³ m⁻⁹ | 4.317e-5 |
# | Li₂S | 2.75e-5 m⁶ mol⁻² s⁻¹ | 3.0e4 mol³ m⁻⁹ | 2.768e-5 |
#
# Three settings return the published curves instead, also after the dip: a molar volume of Li₂S of 7.6e-5 m³/mol,
# $k$(Li₂S) = 1.0e-5 m⁶ mol⁻² s⁻¹ (so that the product of the two stays as printed), and a flux proportional to the
# porosity to the power 1.5. Use them to compare with the paper, not to model a cell.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.37-kumaresan-lithium-sulfur-cell"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_coefficient_matrix, NumJac, newton and the
# checks. numpy and scipy: the closed forms and the 0-D route.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
from pymrm.checks import check_jacobian, observed_orders
import model as M
from model import Case, factors, run0, run1

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    display(Markdown(re.sub(r"<<(\w+):?([^<>]*)>>", lambda m: format(v[m.group(1)], m.group(2)), text)))


# %% [markdown]
# ## Background
#
# Sulfur holds up to sixteen electrons per S₈ ring, but neither sulfur nor Li₂S conducts electrons. The cell works
# because sulfur dissolves: the electrolyte carries dissolved S₈ and **polysulfides**, chains of two to eight sulfur
# atoms with two negative charges. A measured discharge shows two **plateaus** (stretches of nearly constant voltage):
# the first while long chains form, the second while S²⁻ forms and precipitates with Li⁺ as Li₂S. Between them
# lies a small **dip**, a local minimum of the voltage.
#
# The paper explains the dip by slow precipitation: S²⁻ builds up above its solubility until enough Li₂S is
# present to take it up (pp. A580 and A581). This page does not question that. It asks a practical question: does the
# printed parameter set return the printed results? The paper prints two results as numbers, both in Ah per g of S₈
# (p. A580): point A, where the product $[\mathrm{Li^+}]^2[\mathrm{S^{2-}}]$ passes the solubility product (0.324), and
# point B, where the excess of S²⁻ is largest (0.409). Everything else is drawn in figures.
#
# The question has a history. Ghaznavi's thesis (Waterloo, 2015) uses this model and reports that "the reported
# parameters cause the simulation result to diverge" (p. 11). That remark is the starting point here.

# %% [markdown]
# ## The published model
#
# One space coordinate $x$: lithium at $x = 0$, a porous separator of 9 µm, a porous cathode of 41 µm. The pores hold
# the liquid. The **porosity** $\varepsilon$ is the volume fraction of liquid; five solids can take space from it.
#
# **Reactions (Eqs. 1 to 11, Table I).** At the lithium, Li → Li⁺ + e⁻. In the cathode five steps with one electron
# each: ½S₈ → ½S₈²⁻, 3/2 S₈²⁻ → 2S₆²⁻, S₆²⁻ → 3/2 S₄²⁻, ½S₄²⁻ → S₂²⁻, ½S₂²⁻ → S²⁻. Solid S₈ dissolves; Li₂S₈,
# Li₂S₄, Li₂S₂ and Li₂S can precipitate.
#
# **Balances (Eqs. 12, 28, 29).** For the eight dissolved species $i$ and the five solids $k$
#
# $$\frac{\partial(\varepsilon C_i)}{\partial t} = -\frac{\partial N_i}{\partial x} + r_i - \sum_k\gamma_{ik}R'_k,\qquad
# \frac{\partial\varepsilon_k}{\partial t} = V_k R'_k,\qquad \frac{\partial\varepsilon}{\partial t} = -\sum_k V_k R'_k .$$
#
# **Precipitation (Eq. 27).** A solid grows in proportion to the amount present and to the excess of the ionic product:
#
# $$R'_k = k_k\,\varepsilon_k\Big(\prod_i C_i^{\gamma_{ik}} - K_k\Big).$$
#
# The ratio of the product to $K_k$ is the **supersaturation**: above one the solid grows, below one it dissolves.
# The units of $k_k$ and $K_k$ matter here, because the product has three concentrations in it: for a lithium salt,
# going from mol/L to mol/m³ multiplies $K$ by $10^9$ and $k$ by $10^{-6}$.
#
# **Flux (Eq. 13).** Diffusion and migration in the field of the liquid potential $\phi_2$:
# $N_i = -D_{i0}\,\varepsilon^{m}\left(\partial C_i/\partial x + z_i \frac{F}{RT} C_i\,\partial\phi_2/\partial x\right)$.
# Read literally, Eq. 13 with $D_i = D_{i0}\varepsilon^{1.5}$ gives $m = 2.5$; the end profile of Fig. 3b corresponds to
# $m = 1.5$ (R6), which every run uses unless stated.
#
# **Electrode kinetics (Eqs. 14 to 21).** Each step follows a Butler-Volmer law with both transfer coefficients 0.5 and
# an overpotential $\eta_j = \phi_1 - \phi_2 - U_{j,ref}$, where $\phi_1$ is the potential of the solid. The open-circuit
# potential, the voltage without current, is $U_{j,ref} = U_j^\theta - \frac{RT}{F}\sum_i s_{ij}\ln(C_{i,ref}/1000)$. The
# area per volume falls as the pores fill: $a = a_0(\varepsilon/\varepsilon_{initial})^{\xi}$, $\xi = 1.5$.
#
# **Charge (Eqs. 22 to 25).** The liquid carries $i_e = F\sum_i z_i N_i$, the solid $i_s = -\sigma\,\partial\phi_1/\partial x$;
# what leaves one enters the other, $\partial i_e/\partial x = a\sum_j i_j = -\partial i_s/\partial x$.
#
# **Ends (Eqs. 30 to 39).** At $x = 0$ only Li⁺ enters, $N_{Li} = I/F$, and $\phi_1 = 0$. At $x = L$ no species
# leaves and the solid carries the current. The cell voltage is $\phi_1(L)$.
#
# | symbol | in `model.py` |
# |---|---|
# | $C_i$, $\varepsilon_k$, $\phi_2$, $\phi_1$ | fields `SP`, `SO` (as logarithms), `PH2`, `PH1` |
# | $k_k$, $K_k$, $V_k$ | `Case.rate_constants()`, `solubility_products()`, `volumes()` |
# | $s_{ij}$, $\gamma_{ik}$ | `S_IJ`, `GAMMA` |
# | $m$, $\xi$ | `Case.transport`, `Case.xi` |

# %% [markdown]
# ## Parameters and assumptions
#
# Tables II to V are in `model.py`, digit by digit; the paper marks nearly all of them as assumed. In Table V the four
# lithium salts carry the units "m⁶ mol² s⁻¹" for $k$ and "mol³ m⁻⁹" for $K$. For Li₂S₂ the caption of Fig. 7 and
# p. A581 give the same $k$ digits with the unit s⁻¹.
#
# **Not found in the paper** (all seven pages and the symbol list searched): the temperature of the simulations, $\sigma$,
# the cut-off voltage, the molar mass used for S₈, and the grid. **CHOSEN** here:
#
# - 298.15 K, inferred from Table III (R1);
# - $\sigma$ = 1 S/m, so large that the solid is at one potential;
# - cut-off 1.9 V in the 1-D model and 1.8 V in the 0-D route, where the curve is vertical;
# - $M(\mathrm{S_8})$ = 256.52 g/mol; Li⁺ at the start set to exact electroneutrality;
# - the initial volume fractions of Table IV (1e-6 and 1e-7), although p. A578 says that they are zero at the
#   start: with Eq. 27 a solid that is absent cannot start to grow;
# - all thresholds of the claims. They were set with planning values of the same quantities known, so passing them is no
#   surprise; the break table shows what each can detect.

# %%
DATA = load_data("kumaresan2008-figs3-7.csv", page=PAGE, dtype={"figure": str})
print(cite_data(load_meta("kumaresan2008-figs3-7.csv", page=PAGE)))


def read(figure, quantity, x=None):
    """One digitised number, or the table of a curve when ``x`` is None."""
    d = DATA[(DATA.figure == figure) & (DATA.quantity == quantity)]
    if x is None:
        return d[["x", "value"]].to_numpy(float).T
    d = d[np.isclose(d.x.astype(float), x)]
    assert len(d) == 1, (figure, quantity, x)
    return float(d.value.iloc[0])


C0 = Case()  # Table V in mol/L, every other constant as printed
CP = M.PRINTED  # Table V in the printed unit
CV = Case(v_li2s=M.V_FIG)  # the volume that the published curves correspond to, k V as printed
CV0 = replace(CV, deposit="cathode")  # the same for the 0-D route, deposit in the cathode only
LOAD = M.sulfur_load()
BOUND = M.solid_bound(M.SOL0_CAT[0], M.V_MOL[0], M.V_MOL[4], dissolved=M.dissolved_sulfur())
say("The cathode holds <<g:.2f>> g of solid sulfur per m². At 0.394 A/m² and sixteen electrons per S₈ that lasts "
    "<<h:.1f>> h and gives <<q:.3f>> Ah/g.", g=LOAD["g"], h=LOAD["hours"], q=LOAD["capacity"])

# %% [markdown]
# ## The data
#
# The curves in Figs. 3 to 7 are the authors' **simulations**, read here from the figures (DIGITISED, tier 4; the
# sidecar gives the reading errors). They are not measurements. Used: Li⁺, S₄²⁻ and S²⁻ over the cell (Fig. 3), Li₂S
# (Fig. 4), cell voltage and lithium potential (Fig. 5), and the runs with other rate constants (Figs. 6 and 7). Left out:
# Fig. 1, a measured discharge of a cell that the paper does not describe by these parameters; the averaged
# concentrations of Fig. 4 other than Li₂S; curve b of Fig. 6. The paper states: "No attempt has been made to do a
# quantitative comparison between the experimental and simulated discharge profiles." (p. A581).
#
# The time label 57.7 h of Fig. 3 is longer than the 57.0 h at which the curve of Fig. 4 ends; both are taken as the end
# of the discharge.

# %% [markdown]
# ## PyMRM implementation
#
# **1-D model** (`Cell1D`). Each cell has fifteen unknowns: the logarithms of eight concentrations and five solid
# fractions, $\phi_2$ and $\phi_1$. Logarithms, because dissolved S₈ falls below $10^{-15}$ mol/m³. The two
# potentials as fields keep every coupling local to a cell or its neighbours, so the Jacobian is block tridiagonal.
#
# - `construct_grad` and `construct_div` with `nu=0` (Cartesian). Zero gradients at both ends; the currents that cross the
#   ends enter as given face fluxes, $I/F$ of Li⁺ at the lithium and $I$ in the solid at the collector.
# - Face values: the harmonic mean (weighted with the half cells) of $\varepsilon^{m}$, since the porosity jumps at the
#   interface; the arithmetic mean of the concentration in the migration term.
# - `NumJac((n, 15))` for reactions and precipitation, which couple the fields of one cell; the exact Jacobian for the
#   fluxes. `check_jacobian` below compares both with central differences.
# - BDF2 with variable steps in the stored amounts $\varepsilon C_i$ and $\varepsilon_k$, so that sulfur, lithium and charge are conserved.
# - 8 + 12 cells, widths growing by 1.25 away from the interface, where the deposit in the separator sits.
# - A smooth floor on the porosity, $(\varepsilon + \sqrt{\varepsilon^2 + 4\delta^2})/2$ with $\delta = 10^{-3}$, guards
#   the cells next to the interface; the next cell prints how much it moves them.
#
# **0-D route** (`Cell0D`, scipy only). The same laws with one well-mixed liquid over separator and cathode. With all
# transfer coefficients 0.5 the charge balance is a quadratic with a closed solution. It shares the constants and the
# closed forms with the 1-D model, but no discretisation. It needs one input that it cannot calculate: whether the
# deposit forms in both regions (`deposit="both"`) or in the cathode only.

# %%
cell = M.Cell1D(C0)
_rng = np.random.default_rng(0)
_y = cell.initial()
_y[:, :13] += 0.3 * _rng.standard_normal((cell.n, 13))
_y[:, 8:13] -= 0.5
_m = cell.stored(_y)
_j = check_jacobian(lambda v: cell.residual(v, _m, 1.5, 50.0, _m), _y, rtol=1e-3)
assert _j["ok"]
print(f"check_jacobian at a perturbed state: relative mismatch below 1e-3 (here {_j['max_rel_error']:.1e})")

R1 = run1(C0)  # printed volume
RV = run1(CV)  # volume of the published curves
R25 = run1(replace(CV, transport=2.5))  # Eq. 13 read literally
R7 = run1(replace(CV, k_factor=factors(li2s2=M.K7B_FIT)))  # curve b of Fig. 7
print("1-D runs, lowest porosity of the grid and largest shift by the floor:")
for _n, _o in (("printed volume", R1), ("7.6e-5", RV), ("7.6e-5, m = 2.5", R25), ("7.6e-5, faster Li2S2", R7)):
    print(f"  {_n:22s} {_o.eps_min:.3f}   below 1e-5 (here {_o.floor_shift:.0e})")
    assert _o.floor_shift < 1e-5

# %%
# Check values from other scripts (see the sidecar): every function of the page, before the first claim.
o0, op, oV, oc = run0(C0), run0(CP), run0(CV), run0(CV0)
c = {f"ref_U{j + 2}_V": u for j, u in enumerate(M.reference_potentials())}
c |= {"ref_spread_298.15_mV": 1e3 * M.spread(298.15), "ref_spread_303.15_mV": 1e3 * M.spread(303.15),
      "load_S8_mol_m2": LOAD["mol"], "load_S8_g_m2": LOAD["g"], "load_capacity_Ah_g": LOAD["capacity"],
      "load_time_h": LOAD["hours"], "ref_C_Li": M.initial_concentrations()[0],
      "bound_eps_Li2S": M.solid_bound(0.16, M.V_MOL[0], M.V_MOL[4]),
      "bound_eps_Li2S_with_dissolved": M.solid_bound(0.16, M.V_MOL[0], M.V_MOL[4], dissolved=M.dissolved_sulfur(False))}
_c0 = M.initial_concentrations()
SAT = {n: [M.supersaturation(_c0[0], _c0[i], M.K_SP[k], ksp_unit=u) for u in ("mol/m3", "mol/L")]
       for n, i, k in (("Li2S8", 2, 1), ("Li2S4", 4, 2), ("Li2S2", 5, 3), ("Li2S", 6, 4))}
c |= {f"sat_{n}_as_printed": SAT[n][0] for n in ("Li2S8", "Li2S4", "Li2S")}
(_b, _vb), _e = o0.point_b(), o0.state()
c |= dict(z_A=o0.point_a(), z_B=_b, z_VB=_vb, z_qend=o0.q_end, z_Li_10h=o0.state(hours=10)["c"][0],
          z_Li_14h=o0.state(hours=14)["c"][0], z_S4_14h=o0.state(hours=14)["c"][4], z_as_printed_qend=op.q_end)
c |= {"z_V_0.2": o0.state(0.2)["V"], "z_as_printed_V_0.2": op.state(0.2)["V"]}
K_ONLY = Case(molar_k=(False,) * 4)  # k as printed, K in mol/L
RATE_ONLY = Case(molar_ksp=(False,) * 4)  # k in mol/L, K as printed
c |= {"z_kL_KspSI_B": run0(RATE_ONLY).point_b()[0], "z_kL_KspSI_qend": run0(RATE_ONLY).q_end,
      "z_kSI_KspL_A": run0(K_ONLY).point_a(), "z_kSI_KspL_B": run0(K_ONLY).point_b()[0]}
for s in (1e-6, 1e-8):
    c[f"z_seed{s:.0e}_B"], c[f"z_seed{s:.0e}_VB"] = run0(Case(seed=s)).point_b()
for f in (0.1, 10):
    c[f"z_k_x{f}_B"], c[f"z_k_x{f}_VB"] = run0(Case(k_factor=factors(li2s=f))).point_b()
KSP3 = Case(ksp_factor=factors(li2s=3))
c["z_Ksp_x3_A"] = run0(KSP3).point_a()
WIN = M.windows(C0)
c["z_Ksp_factor_A0.3235"], c["z_Ksp_factor_A0.3245"] = WIN["ksp"]
c["z_k_factor_B0.4095"], c["z_k_factor_B0.4085"] = WIN["k"]
c["z_thesis_constants_B"] = run0(Case(**M.THESIS)).point_b()[0]
c["z_V7.6e-5_separator_porosity_end"] = oV.state()["eps_sep"]
for tag, o in (("d_", R1), ("d_V7.6e-5_", RV)):
    _pb = o.point_b()
    c |= {tag + "A": o.point_a(), tag + "B": _pb[0], tag + "VB": _pb[1], tag + "V1": o.at(o.volt, 1.0),
          tag + "V15": o.at(o.volt, 1.5), tag + "eLi2S": o.sol_cat[-1, 4], tag + "Liend": o.c_cat[-1, 0],
          tag + "epsc": o.eps_cat[-1], tag + "qend": o.q_end, tag + "eLi2Ssep": o.sol_sep[-1, 4]}
S7B, S7F = factors(li2s2=M.K7B), factors(li2s2=M.K7B_FIT)
DISS = factors(s8=0.025)  # curve c of Fig. 6
B7, B7F = run0(replace(CV0, k_factor=S7B)), run0(replace(CV0, k_factor=S7F))
# four d_ rows are met by the 0-D route, which the page uses for these cases
c |= {"d_V7.6e-5_printed_k_B": run0(replace(CV0, keep_kv=False)).point_b()[0],
      "d_fig6c_B": run0(Case(k_factor=DISS)).point_b()[0],
      "d_fig7b_qend": run0(Case(k_factor=S7B, deposit="cathode")).q_end,
      "d_V7.6e-5_fig7b_qend": B7.q_end, "d_V7.6e-5_fig7b_k0.0575_qend": R7.q_end}
_e = oc.state()
c |= {"c_V7.6e-5_cathode_" + k: v for k, v in dict(
    B=oc.point_b()[0], qend=oc.q_end, V1=oc.state(1.0)["V"], V15=oc.state(1.5)["V"], Liend=_e["c"][0],
    eLi2S=_e["cat"][4], epsc=_e["eps_cat"], fig7b_qend=B7.q_end).items()}
c["c_V7.6e-5_cathode_fig7b_k0.0575_qend"] = B7F.q_end
CHECK = assert_check_values(c, page=PAGE)

# %% [markdown]
# ## Results
#
# ### R1. The open-circuit potentials fix the temperature
#
# Table III says that the reference concentrations were "calculated based on the assumed standard OCPs". If the start is an
# equilibrium, Eq. 21 must give the same potential for all five cathode reactions, and it does at one temperature.

# %%
_T = np.linspace(288.15, 308.15, 401)
_s = np.array([M.spread(t) for t in _T])
say("At 298.15 K the five potentials lie within <<a:.2f>> mV of each other, at 293.15 K within <<b:.1f>> mV and at 303.15 K "
    "within <<c:.1f>> mV; the smallest spread on a scan of 0.05 K is at <<t:.2f>> K. So 298.15 K is inferred. The equality holds "
    "with the concentrations of Eq. 21 in mol/L, as the paper asks (p. A578).",
    a=1e3 * M.spread(298.15), b=1e3 * M.spread(293.15), c=1e3 * M.spread(303.15), t=_T[_s.argmin()])

# %% [markdown]
# ### R2. In the printed units the start is already supersaturated

# %%
print("ionic product over solubility product at t = 0")
print(f"{'salt':8s}{'K in mol3 m-9 (printed)':>26s}{'K in mol3 L-3':>18s}")
for n, (a, b) in SAT.items():
    print(f"{n:8s}{a:26.4g}{b:18.2e}")
SINGLE = [run0(Case(**M.one_printed(i))) for i in range(4)]
print("\nend of the discharge (Ah/g) with the unit of one salt as printed and the other three in mol/L")
for n, o in zip(SAT, SINGLE):
    print(f"  {n:6s} {o.q_end:.3f}")
say("In the printed units all four salts are supersaturated before any current flows, and the discharge stops at <<e:.3f>> Ah/g. "
    "Li₂S₈, Li₂S₄ and Li₂S₂ each stop it early on their own. Li₂S alone in its printed unit does not (<<l:.2f>> Ah/g), but then "
    "there is no point A and no dip.", e=op.q_end, l=SINGLE[3].q_end)

# %% [markdown]
# ### R3. In mol/L the model returns points A and B

# %%
READINGS = [("k and K in mol/L (taken)", C0), ("as printed", CP), ("k in mol/L, K as printed", RATE_ONLY),
            ("k as printed, K in mol/L", K_ONLY)]


def dip(o):
    """Point B, or None when the curve has no interior minimum before its end."""
    try:
        return o.point_b()
    except ValueError:
        return None


print(f"{'reading of the four lithium salts':36s}{'A':>9s}{'B':>9s}{'end':>9s}   Ah/g")
print(f"{'the paper':36s}{0.324:9.3f}{0.409:9.3f}{read('5', 'V end')[0, 0]:9.3f}   (end: DIGITISED, Fig. 5)")
for n, cs in READINGS:
    o = run0(cs)
    a, b = o.point_a(), dip(o)
    print(f"{n:36s}{'none' if a is None else f'{a:.4f}':>9s}{'none' if b is None else f'{b[0]:.4f}':>9s}{o.q_end:9.3f}")
A1, (B1, VB1) = R1.point_a(), R1.point_b()
A0, (B0, VB0) = o0.point_a(), o0.point_b()
print(f"{'taken, 1-D model':36s}{A1:9.4f}{B1:9.4f}{R1.q_end:9.3f}")
_h = [(h, o0.state(hours=h)["c"]) for h in (10, 14)]
print("\nbefore the dip, 0-D against the figures (DIGITISED): Li+, S4^2-, S^2- in mol/m3")
for h, cc in _h:
    print(f"  {h} h: {cc[0]:.0f} ({read('3a', 'C_Li', h):.0f}), {cc[4]:.0f} ({read('3b', f'C_S4 {h} h', 20):.0f}), "
          f"{cc[6]:.3g} ({read('3c', f'C_S {h} h', 20):.3g})")
say("The two routes give A = <<a:.5f>> and <<a1:.5f>>, B = <<b:.5f>> and <<b1:.5f>> Ah/g (0-D, 1-D); the paper prints 0.324 and 0.409. Of the four readings "
    "only the one with both constants in mol/L returns both numbers. A rounds to 0.324 with a margin of only <<m:.0e>>, and it "
    "falls by <<t:.1e>> Ah/g per K, so \"returns\" means within 0.001. The text of p. A579 gives "
    "S₄²⁻ as about 1000 mol/m³ at 14 h; Fig. 3b reads <<r:.0f>> and the model gives <<s:.0f>>.",
    a=A0, a1=A1, b=B0, b1=B1, m=A0 - 0.3235, t=(run0(Case(temperature=293.15)).point_a() - A0) / 5,
    r=read("3b", "C_S4 14 h", 20), s=_h[1][1][4])

# %% [markdown]
# **Main figure.** The published curve, the model in mol/L with the printed volume of Li₂S, the model with the larger
# volume of R5, and the model in the printed units.

# %%
fig, ax = plt.subplots(figsize=(7.6, 4.6))
_q, _v = op.curve()
ax.plot(_q, _v, color="C3", lw=2, label="units as printed: stops at 0.22 Ah/g")
ax.plot(R1.q, R1.volt, color="C0", lw=2, label="mol/L, printed volume of Li₂S")
ax.plot(RV.q, RV.volt, color="C2", lw=1.5, ls="--", label="mol/L, 2.75 times that volume")
_x, _y5 = read("5", "V")
ax.plot(_x, _y5, "ko", ms=5, label="published curve, Fig. 5 (DIGITISED)")
ax.plot(*[[w] for w in read("5", "V minimum")[:, 0]], "ko", ms=5)
ax.plot(*[[w] for w in read("5", "V end")[:, 0]], "ko", ms=5)
for x, n in ((0.324, "A"), (0.409, "B")):
    ax.axvline(x, color="0.4", ls=":", lw=1)
    ax.text(x + 0.008, 2.36, n, fontsize=12)
ax.set(xlabel="discharge capacity, Ah per g of S₈", ylabel="cell voltage, V", ylim=(1.9, 2.5), xlim=(0, 1.75),
       title="Discharge at 0.394 A/m²")
ax.legend(fontsize=8.5, loc="lower left", bbox_to_anchor=(0.3, 0.02))
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R4. Points A and B measure two digits, both of Li₂S
#
# A depends on $K$(Li₂S) and B on $k$(Li₂S). So each printed number can be turned round: which constant returns it
# within its rounding?

# %%
LI2S8 = [Case(k_factor=factors(li2s8=0)), Case(k_factor=factors(li2s8=1000)), Case(ksp_factor=factors(li2s8=0.01))]


def shift(cases, ref=C0):
    """Largest change of A, B and the end of the discharge (Ah/g) over a list of cases."""
    f = lambda o: np.array([o.point_a(), o.point_b()[0], o.q_end])  # noqa: E731
    return float(max(np.abs(f(run0(k)) - f(run0(ref))).max() for k in cases))


S4_END = {f: run0(replace(CV0, ksp_factor=factors(li2s4=f))).q_end for f in (1, 0.5, 0.2)}
say("- **Li₂S.** A between 0.3235 and 0.3245 needs <<k0:.3f>> to <<k1:.3f>> times the printed digits of $K$; B between 0.4085 "
    "and 0.4095 needs <<r0:.3f>> to <<r1:.3f>> times those of $k$. Both windows hold 1, in mol/L. With every other constant as printed, and at 298.15 K, this fixes the "
    "two digits within 7 and 10 %, which excludes another power of ten. At 293.15 K the window of $K$ would end at <<cold:.2f>>.\n"
    "- **The other three salts are not tested by A and B.** In the printed unit each of them alone stops the discharge "
    "before 0.9 Ah/g (R2), and the published curves run to 1.654. Their digits are tested less: with the volume of R5, half the "
    "$K$ of Li₂S₄ ends the discharge at <<h:.3f>> and a fifth at <<f:.3f>> Ah/g, against <<o:.3f>> and the published 1.654. Li₂S₂ is tested by Fig. 7 (R7).\n"
    "- **For Li₂S₈ no digit is tested.** Without its precipitation, with 1000 times its $k$, or with a hundredth of its $K$, "
    "A, B and the end move by less than 1e-4 Ah/g (here <<s:.0e>>).\n"
    "- **The initial amount of Li₂S is a weak input.** From 1e-8 to 1e-6 the voltage at B moves by <<d0:.1f>> and <<d1:.1f>> mV "
    "per factor of ten, against <<e0:.0f>> and <<e1:.0f>> mV for $k$. With 1e-5 B is at <<b5:.4f>> and the window of $k$ ends at "
    "<<w5:.2f>>: a seed a hundred times larger would return B with about half the $k$.",
    k0=WIN["ksp"][0], k1=WIN["ksp"][1], r0=WIN["k"][0], r1=WIN["k"][1], h=S4_END[0.5], f=S4_END[0.2], o=S4_END[1], s=shift(LI2S8),
    cold=M.windows(Case(temperature=293.15))["ksp"][1], d0=1e3 * (VB0 - c["z_seed1e-08_VB"]), d1=1e3 * (c["z_seed1e-06_VB"] - VB0),
    e0=1e3 * (VB0 - c["z_k_x0.1_VB"]), e1=1e3 * (c["z_k_x10_VB"] - VB0), b5=run0(Case(seed=1e-5)).point_b()[0],
    w5=M.windows(Case(seed=1e-5))["k"][1])

# %% [markdown]
# **Two later works** list constants for the same law. Ghaznavi (2015) starts from this model with its own constants;
# Zhang et al. (2015) use a lumped model with one precipitating solid and constants "obtained from calibrating the model
# with measured discharge curves" (manuscript p. 6).

# %%
print("rate constants in m6 mol-2 s-1, solubility products in mol3 m-9")
print(f"{'':24s}{'printed 2008':>14s}{'mol/L reading':>15s}{'later work':>12s}{'over mol/L':>12s}{'over printed':>14s}")
_k, _K = M.K_RATE, M.K_SP
LATER = [("k Li2S8, Ghaznavi", _k[1], M.MOLAR_K, 1e-11), ("k Li2S4, Ghaznavi", _k[2], M.MOLAR_K, 9.98e-12),
         ("k Li2S2, Ghaznavi", _k[3], M.MOLAR_K, 9.98e-9), ("k Li2S, Ghaznavi", _k[4], M.MOLAR_K, 6.875e-5),
         ("K Li2S to charge, Gh.", _K[4], M.MOLAR_KSP, 3e7 * 9.95e-4),
         ("k Li2S, Zhang et al.", _k[4], M.MOLAR_K, 1.5e-5), ("K Li2S, Zhang et al.", _K[4], M.MOLAR_KSP, 1.0e3)]
for n, p, u, w in LATER:
    print(f"{n:24s}{p:14.3g}{p * u:15.3g}{w:12.3g}{w / (p * u):12.2g}{w / p:14.2g}")
say("Sources: Ghaznavi, Table 2.7 (p. 25, all marked assumed) and p. 58 (the run that it charges has $3\\times 10^7$ times its own "
    "$K$(Li₂S) of 9.95e-4); Zhang et al., Table 1 (manuscript p. 14). The rate constants of both works, and the two $K$(Li₂S) in the "
    "table, lie nearer to the mol/L reading than to the printed one. Ghaznavi's $K$ for the discharge are another matter: they are set so that the cell starts at "
    "equilibrium (p. 37). Neither text says that a unit was changed (thesis: pp. 11, 25, 37, 55 and 58 read, its text layer searched for "
    "the words unit, liter and misprint; Zhang et al.: the same search of the manuscript). With Ghaznavi's constants the 0-D route has its dip at <<b:.3f>> Ah/g and no point A. "
    "What is new here is that the printed digits themselves return the printed results. **Not read:** Ghaznavi and Chen, parts I "
    "to III, in the Journal of Power Sources.", b=c["z_thesis_constants_B"])

# %% [markdown]
# ### R5. After the dip: more solid than the sulfur can form
#
# The cathode starts with a volume fraction 0.160 of sulfur. If every sulfur atom of it, and every one dissolved in
# separator and cathode, ends as Li₂S in the cathode, the volume fraction follows from the molar volumes alone.

# %%
FIG_SOLID = read("7", "eps_Li2S end curve a", 1.654)
TARGETS = np.array([read("3a", "C_Li", 57.7), FIG_SOLID, read("4", "eps_Li2S", 1.0), read("4", "eps_Li2S", 1.5),
                    read("5", "V", 1.5), read("5", "V end")[0, 0]])
ERRORS = np.array([10, 0.003, 0.003, 0.003, 0.002, 0.003])
V6 = M.volumes_from_reads(CV0, TARGETS)
V6_ERR = np.array([np.ptp([M.volumes_from_reads(CV0, TARGETS + s * ERRORS)[j] for s in (-1, 1)]) / 2 for j in range(6)])
_p0, _pv = M.six_reads(run0(replace(C0, deposit="cathode"))), M.six_reads(oc)
print(f"{'read':24s}{'figure':>9s}{'V printed':>11s}{'V 7.6e-5':>10s}{'V that returns it, m3/mol':>28s}")
for n, t, a, b, v, e in zip(M.SIX_READS, TARGETS, _p0, _pv, V6, V6_ERR):
    print(f"{n:24s}{t:9.4g}{a:11.4g}{b:10.4g}{v:18.3e} +- {e:.0e}")


def u1(o):
    """U1,avg of Eq. 41 at 1.6 Ah/g, V, with the average of Li+ over the separator."""
    return M.R * 298.15 / M.F * float(np.log(o.at(o.c_sep[:, 0], 1.6) / 1000))


say("**The bound is <<b:.4f>>; Figs. 4 and 7 end at <<f:.4f>>**, <<r:.2f>> times as much. No rate law enters that statement. Six "
    "reads of the figures (DIGITISED) that depend on the volume of Li₂S are each returned by a volume between <<lo:.2f>>e-5 and <<hi:.2f>>e-5 m³/mol; the page uses 7.6e-5, "
    "<<m:.2f>> times the printed value. These are six reads of three kinds: the amount of solid (the first four, which are one volume "
    "balance), the voltage of the second plateau, and the capacity at the end.\n\n"
    "Two checks played no part in the choice of 7.6e-5. The lithium potential $U_{1,avg}$ of Fig. 5 at 1.6 Ah/g reads <<u:.4f>> V; the 1-D model gives "
    "<<uv:.4f>> V with 7.6e-5 and <<up:.4f>> V with the printed volume. And curve b of Fig. 7 (R7).\n\n"
    "In all these runs $k V$ of Li₂S is kept as printed, so $k$ = 1.0e-5 m⁶ mol⁻² s⁻¹ goes with 7.6e-5. With the printed $k$ the dip moves to <<nk:.4f>> Ah/g. "
    "With $kV$ kept B is at <<bv0:.4f>> (0-D) and <<bv1:.4f>> Ah/g (1-D); agreement of B with the printed 0.409 within 0.001 holds there too, but it no longer rounds to 0.409 in every route.",
    b=BOUND, f=FIG_SOLID, r=FIG_SOLID / BOUND, lo=V6.min() * 1e5, hi=V6.max() * 1e5, m=M.V_FIG / M.V_MOL[4],
    u=read("5", "U1avg", 1.6), uv=u1(RV), up=u1(R1), nk=c["d_V7.6e-5_printed_k_B"], bv0=oc.point_b()[0],
    bv1=RV.point_b()[0])
say("**Which volume is physical?** The printed one: 45.95 g/mol over 2.768e-5 m³/mol is <<d:.2f>> g/cm³, the density of solid Li₂S; 7.6e-5 would be "
    "<<e:.2f>> g/cm³. Why the published curves correspond to the larger value is not established here.",
    d=45.95e-6 / M.V_MOL[4], e=45.95e-6 / M.V_FIG)


def fall(o):
    """Fall of the second plateau between 1.0 and 1.5 Ah/g, mV."""
    if isinstance(o, M.Cell1D):
        return 1e3 * float(o.at(o.volt, 1.0) - o.at(o.volt, 1.5))
    return 1e3 * float(o.state(1.0)["V"] - o.state(1.5)["V"])


FALL_FIG = 1e3 * (read("5", "V", 1.0) - read("5", "V", 1.5))
XI0 = replace(CV0, xi=0.0)
say("**The fall of the second plateau** between 1.0 and 1.5 Ah/g is <<f:.0f>> mV in Fig. 5, <<v:.1f>> mV in the 1-D model with "
    "7.6e-5 and <<p:.1f>> mV with the printed volume. It takes both the large deposit and the area law: with the large volume and $\\xi$ = 0 (no loss of area) "
    "it is <<x:.1f>> mV (0-D).", f=FALL_FIG, v=fall(RV), p=fall(R1), x=fall(run0(XI0)))

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
for o, col, ls, lab in ((R1, "C0", "-", "printed volume"), (RV, "C2", "--", "2.75 times that volume")):
    a1.plot(o.q, o.sol_cat[:, 4], color=col, ls=ls, label=lab)
    a2.plot(o.q, o.c_cat[:, 0] / 1000, color=col, ls=ls, label=lab)
a1.plot(*read("4", "eps_Li2S"), "ko", ms=5, label="Fig. 4 (DIGITISED)")
a1.plot(1.654, FIG_SOLID, "ks", ms=5, mfc="none", label="end, Fig. 7 (DIGITISED)")
a1.axhline(BOUND, color="C3", lw=1.5, ls=":")
a1.text(0.03, BOUND + 0.015, f"all sulfur as Li₂S at the printed volume: {BOUND:.2f}", color="C3", fontsize=8.5)
a1.set(xlabel="Ah per g of S₈", ylabel="volume fraction of Li₂S in the cathode", ylim=(0, 0.85))
_x3, _y3 = read("3a", "C_Li")
a2.plot([R1.capacity(h) if h < 57 else 1.6536 for h in _x3], _y3 / 1000, "ko", ms=5, label="Fig. 3a (DIGITISED)")
a2.set(xlabel="Ah per g of S₈", ylabel="Li⁺ in the cathode, mol/L", ylim=(0, 6.5))
for a in (a1, a2):
    a.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R6. What needs the space coordinate: where the deposit forms, and the profiles

# %%
END = {n: M.end_profile(o, read("3b", "C_S4 57.7 h", 33)) for n, o in (("m = 1.5", RV), ("m = 2.5", R25))}
_xs, _s4 = read("3b", "C_S4 57.7 h")
_xc, _s2 = read("3c", "C_S 57.7 h")
RV40 = run1(CV, n_sep=16, n_cat=24, grade=1.25**0.5)
E40 = M.end_profile(RV40, read("3b", "C_S4 57.7 h", 33))
print("state at which S4^2- at 33 um equals the figure; concentrations in mol/m3")
print(f"{'x, um':>7s}{'Fig. 3b':>10s}" + "".join(f"{n:>10s}" for n in END) + f"{'Fig. 3c':>12s}" + "".join(f"{n:>10s}" for n in END))
for x, s2 in zip(_xc, _s2):
    f4 = dict(zip(_xs, _s4)).get(x)
    print(f"{x:7.1f}{f4 if f4 else '':>10}" + "".join(f"{float(e['s4'](x)):10.2e}" for e in END.values())
          + f"{s2:12.2e}" + "".join(f"{float(e['s'](x)):10.2e}" for e in END.values()))


def profile_ratio(e):
    """S4^2- at 0.6 um over that at 33 um, model over figure."""
    return float(e["s4"](0.6) / e["s4"](33.0)) / (read("3b", "C_S4 57.7 h", 0.6) / read("3b", "C_S4 57.7 h", 33))


say("**The 0-D route needs to be told where the deposit forms.** Spread over both regions, the large volume overfills the separator "
    "(porosity <<n:.2f>> at the end). Kept in the cathode, the 0-D route ends at <<q0:.4f>> Ah/g with <<v0:.4f>> V at 1.5 Ah/g; the 1-D "
    "model gives <<q1:.4f>> and <<v1:.4f>>. The 1-D model calculates the split: Li₂S fills <<s:.3f>> of the separator on average, close to the "
    "interface, and <<k:.3f>> of the cathode. The lowest porosity (<<e:.2f>>) is in a cell next to the interface and falls to <<e4:.2f>> on 40 cells, so it "
    "is no result; the end of the discharge moves by less than 1e-4 Ah/g (here <<dq:.0e>>).\n\n"
    "**The end profile of S₄²⁻ tells the two exponents of the flux apart**, with the printed diffusion coefficients. From the lithium side to the cathode it falls by a factor "
    "<<rf:.0f>> in Fig. 3b, <<r1:.0f>> in the model with $\\varepsilon^{1.5}$ and <<r2:.0f>> with $\\varepsilon^{2.5}$. The factor is not grid converged, because it "
    "crosses the nearly closed cells at the interface: on 40 cells it is <<r4:.0f>> with $\\varepsilon^{1.5}$, still far from the other exponent. A, B and the end of the discharge do "
    "not tell the two apart.",
    n=oV.state()["eps_sep"], q0=oc.q_end, v0=oc.state(1.5)["V"], q1=RV.q_end, v1=float(RV.at(RV.volt, 1.5)), s=RV.sol_sep[-1, 4],
    k=RV.sol_cat[-1, 4], e=RV.eps_min, e4=RV40.eps_min, dq=abs(RV40.q_end - RV.q_end), rf=read("3b", "C_S4 57.7 h", 0.6) / read("3b", "C_S4 57.7 h", 33),
    r4=float(E40["s4"](0.6) / E40["s4"](33.0)), **{f"r{i + 1}": float(e["s4"](0.6) / e["s4"](33.0)) for i, e in enumerate(END.values())})

fig, ax = plt.subplots(figsize=(6.8, 4.0))
_x = np.linspace(RV.x_c[0] * 1e6, RV.x_c[-1] * 1e6, 300)
ax.semilogy(_x, END["m = 1.5"]["s4"](_x), color="C2", label="model, flux $\\propto\\varepsilon^{1.5}$")
ax.semilogy(_x, END["m = 2.5"]["s4"](_x), color="C1", ls="--", label="model, flux $\\propto\\varepsilon^{2.5}$ (Eq. 13 literally)")
ax.semilogy(_xs, _s4, "ko", ms=5, label="Fig. 3b (DIGITISED)")
ax.axvline(9, color="0.5", ls=":")
ax.text(1.0, 4e-4, "separator", color="0.4", fontsize=9)
ax.text(10.0, 4e-4, "cathode", color="0.4", fontsize=9)
ax.set(xlabel="distance from the lithium, µm", ylabel="S₄²⁻, mol/m³", ylim=(3e-4, 1), title="End of the discharge")
ax.legend(fontsize=8.5)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R7. The runs with other rate constants (Figs. 6 and 7)

# %%
Q7, V7 = read("7", "V end curve b")[0, 0], [read("7", "V curve b", x) for x in (1.0, 1.19)]
E7 = [read("7", "eps_Li2S curve b", x) for x in (1.0, 1.19)]
print(f"{'curve b of Fig. 7':34s}{'end':>8s}{'Li2S end':>10s}{'V(1.0)':>9s}{'V(1.19)':>9s}{'Li2S(1.0)':>11s}{'Li2S(1.19)':>11s}")
print(f"{'figure (DIGITISED)':34s}{Q7:8.3f}{read('7', 'eps_Li2S end curve b', 1.3355):10.3f}{V7[0]:9.4f}{V7[1]:9.4f}{E7[0]:11.3f}{E7[1]:11.3f}")
for n, o in (("0-D, k(Li2S2) at the printed 0.05", B7), ("0-D, 15 % more", B7F)):
    _s = [o.state(x) for x in (1.0, 1.19)]
    print(f"{n:34s}{o.q_end:8.3f}{o.state()['cat'][4]:10.3f}{_s[0]['V']:9.4f}{_s[1]['V']:9.4f}{_s[0]['cat'][4]:11.3f}{_s[1]['cat'][4]:11.3f}")
_s = [(float(R7.at(R7.volt, x)), float(R7.at(R7.sol_cat[:, 4], x))) for x in (1.0, 1.19)]
print(f"{'1-D, 15 % more':34s}{R7.q_end:8.3f}{R7.sol_cat[-1, 4]:10.3f}{_s[0][0]:9.4f}{_s[1][0]:9.4f}{_s[0][1]:11.3f}{_s[1][1]:11.3f}")
say("**Fig. 7, faster Li₂S₂.** With 7.6e-5 m³/mol and the printed 0.05 the model ends at <<a:.2f>> Ah/g and the figure at <<f:.3f>>. A $k$(Li₂S₂) 15 % higher, "
    "0.0575, returns the end and the four reads in between within <<dv:.1f>> mV and <<de:.3f>> in volume fraction (0-D). The 0.0575 is this page's fit to the "
    "figure, not a value of the paper; whether another constant would do as well was not tried. With the printed "
    "volume the printed 0.05 ends at <<p:.2f>> Ah/g.\n\n"
    "**Fig. 6, slower dissolution of sulfur.** With $k$(S₈) = 0.025 s⁻¹ the dip moves to <<c0:.4f>> Ah/g (printed volume) or <<c1:.4f>> (7.6e-5); curve c of the figure has it at <<cf:.4f>>.",
    dv=max(1e3 * abs(B7F.state(x)["V"] - v) for x, v in zip((1.0, 1.19), V7)),
    de=max(abs(B7F.state(x)["cat"][4] - v) for x, v in zip((1.0, 1.19), E7)),
    a=B7.q_end, f=Q7, p=c["d_fig7b_qend"], c0=c["d_fig6c_B"], c1=run0(replace(CV0, k_factor=DISS)).point_b()[0],
    cf=read("6", "V minimum curve c")[0, 0])

# %% [markdown]
# ## Validation
#
# Two independent discretisations (scipy's integrator on a 0-D reduction, and the 1-D finite volumes) agree on A and B. The
# 80 check values come from other scripts; the `d_` rows use the same kind of finite-volume scheme as the page and the
# page's author had seen the planner's scripts, so they guard the transcription, not the method. Below: the grid, the time step and the balances.

# %%
FINE = run1(C0, n_sep=16, n_cat=24, grade=1.25**0.5)
STEP = run1(C0, tol=1.25e-4)
EULER = run1(C0, tol=2e-3, order=1)
LADDER = (20, 40, 80, 160)
ORD = {k: observed_orders(lambda n: M.march_fixed(R1, 13.0, 66.0, n, k), LADDER) for k in (2, 1)}
BAL = R1.balances()
print(f"{'B, Ah/g':44s}{'1-D':>9s}   steps")
for n, o in (("page (20 cells, tolerance 5e-4)", R1), ("40 cells", FINE), ("tolerance 1.25e-4", STEP),
             ("backward Euler, tolerance 2e-3", EULER)):
    print(f"{n:44s}{o.point_b()[0]:9.5f}   (here {o.info['steps']})")
print(f"{'0-D route':44s}{B0:9.5f}")
print("\nvoltage 66 min after the state nearest to 13 h (close to the dip), equal steps")
for k, n in ((2, "BDF2"), (1, "backward Euler")):
    print(f"  {n:15s}" + " ".join(f"{float(v):.5f}" for v in ORD[k]["values"]) + "   orders (from three levels) "
          + " ".join(f"{x:.2f}" for x in ORD[k]["orders"]) + f"   limit {float(ORD[k]['extrapolated']):.5f} V")
print(f"  0-D route at the dip: {VB0:.5f} V")
say("**Balances (identities of the scheme: they test the coding only).** Sulfur, lithium against the charge passed, and the net charge close to less than 1e-9 "
    "relative (here <<s:.0e>>, <<l:.0e>>, <<c:.0e>>).", s=BAL["sulfur"], l=BAL["lithium"], c=BAL["charge"])
say("**A rule that was not met.** The planner's first rule, written before any run, asked that the printed volume return the end of the discharge within 0.02 Ah/g "
    "and a Li₂S fraction of 0.77 ± 0.02. Both fail: <<q:.3f>> against 1.654 Ah/g and <<e:.2f>> against <<f:.2f>>. That is how R5 was found.",
    q=R1.q_end, e=R1.sol_cat[-1, 4], f=FIG_SOLID)

# %% [markdown]
# ### Claims and break table
#
# Each number of the message is registered with its check. The break table changes one input at a time and shows that the
# check notices. All figure values are DIGITISED.

# %%
CH = "chosen"
IN6 = (7.5e-5, 7.75e-5)


def six_count(case):
    """How many of the six reads are returned by a volume inside the window, and the distance to its nearer edge."""
    v = M.volumes_from_reads(case, TARGETS)
    gap = np.minimum(v - IN6[0], IN6[1] - v)
    return int((gap > 0).sum()), float(np.abs(gap).min() * 1e5)


def window_width(**kw):
    """Widest of the two factor windows of R4."""
    w = M.windows(C0, **kw)
    return max(w[k][1] - w[k][0] for k in w)


def balance(o):
    """Largest of the three balance drifts."""
    return max(o.balances().values())


SIX = six_count(CV0)
V = lambda r: dict(rtol=r)  # noqa: E731
SPEC = [  # name, kind, value, options
    ("c1_spread_mV", "bound", 1e3 * M.spread(298.15), dict(max=1.0, basis=CH, note="five reference potentials equal at 298.15 K")),
    ("c2_A_0d_gap", "bound", abs(A0 - 0.324), dict(max=1e-3, basis=CH, note="Ah/g, printed 0.324")),
    ("c2_A_1d_gap", "bound", abs(A1 - 0.324), dict(max=1e-3, basis=CH, note="Ah/g, printed 0.324")),
    ("c2_A", "value", A0, V(1e-3)),
    ("c3_B_0d_gap", "bound", abs(B0 - 0.409), dict(max=1e-3, basis=CH, note="Ah/g, printed 0.409; printed volume")),
    ("c3_B_1d_gap", "bound", abs(B1 - 0.409), dict(max=1e-3, basis=CH, note="Ah/g, printed 0.409; printed volume")),
    ("c3_B", "value", B0, V(1e-3)),
    ("c4_end_as_printed", "bound", op.q_end, dict(max=0.3, basis=CH, note="Ah/g; the published end is 1.654")),
    ("c4_end_as_printed_value", "value", op.q_end, V(5e-3)),
    ("c4_saturation", "bound", SAT["Li2S"][0], dict(min=10.0, basis=CH, note="Li2S at t = 0, K as printed")),
    ("c5_ksp_low", "bound", WIN["ksp"][0], dict(max=1.0, basis=CH, note="factor on K(Li2S) for A = 0.3235")),
    ("c5_ksp_high", "bound", WIN["ksp"][1], dict(min=1.0, basis=CH, note="factor on K(Li2S) for A = 0.3245")),
    ("c5_k_low", "bound", WIN["k"][0], dict(max=1.0, basis=CH, note="factor on k(Li2S) for B = 0.4095")),
    ("c5_k_high", "bound", WIN["k"][1], dict(min=1.0, basis=CH, note="factor on k(Li2S) for B = 0.4085")),
    ("c5_width", "bound", window_width(), dict(max=0.15, basis=CH, note="widest of the two windows")),
    ("c5_li2s8_shift", "bound", shift(LI2S8), dict(max=1e-4, basis=CH, note="Ah/g; k of Li2S8 x 0 and x 1000, K x 0.01")),
    ("c6_solid_over_bound", "bound", FIG_SOLID / BOUND, dict(min=2.5, basis=CH, note="DIGITISED 0.7715 over the sulfur bound")),
    ("c6_bound", "value", BOUND, V(1e-6)),
    ("c6_volume_ratio", "value", CV.v_li2s / M.V_MOL[4], V(5e-3)),
    ("c7_six_reads", "exact", SIX[0], dict(margin=SIX[1], min_margin=0.01, note="reads inside 7.5e-5 to 7.75e-5 m3/mol; margin in 1e-5 m3/mol")),
    ("c8_fall_printed_mV", "bound", fall(R1), dict(max=6.0, basis=CH, note="1-D, printed volume")),
    ("c8_fall_gap_1d_mV", "bound", abs(fall(RV) - FALL_FIG), dict(max=3.0, basis=CH, note="against the DIGITISED fall, 7.6e-5")),
    ("c8_fall_gap_0d_mV", "bound", abs(fall(oc) - FALL_FIG), dict(max=3.0, basis=CH, note="the same, 0-D route")),
    ("c9_separator_0d", "bound", oV.state()["eps_sep"], dict(max=0.0, basis=CH, note="porosity at the end, deposit in both regions")),
    ("c9_end_gap", "bound", abs(oc.q_end - RV.q_end), dict(max=3e-3, basis=CH, note="Ah/g, 0-D cathode deposit against 1-D")),
    ("c9_V_gap_mV", "bound", 1e3 * abs(oc.state(1.5)["V"] - float(RV.at(RV.volt, 1.5))), dict(max=3.0, basis=CH, note="at 1.5 Ah/g, 0-D cathode deposit against 1-D")),
    ("c10_seed_mV", "bound", 1e3 * max(VB0 - c["z_seed1e-08_VB"], c["z_seed1e-06_VB"] - VB0), dict(max=7.0, basis=CH, note="V at B per decade of the initial Li2S")),
    ("c11_balances", "bound", balance(R1), dict(max=1e-9, basis="identity", note="sulfur, lithium, net charge")),
    ("c12_grid", "bound", abs(FINE.point_b()[0] - B1), dict(max=5e-4, basis=CH, note="B, 40 against 20 cells, Ah/g")),
    ("c12_step", "bound", abs(STEP.point_b()[0] - B1), dict(max=5e-4, basis=CH, note="B, tolerance / 4, Ah/g")),
    ("c12_order", "bound", ORD[2]["orders"][-1], dict(min=1.7, max=2.2, basis="theory", note="BDF2, finest three levels; window set after the run")),
    ("c13_profile", "bound", profile_ratio(END["m = 1.5"]), dict(min=1 / 1.5, max=1.5, basis=CH, note="S4(0.6 um)/S4(33 um), model over DIGITISED Fig. 3b")),
    ("c13_profile_40", "bound", profile_ratio(E40), dict(min=1 / 1.5, max=1.5, basis=CH, note="the same on 40 cells; not grid converged")),
    ("c14_end_gap_0d", "bound", abs(B7F.q_end - Q7), dict(max=0.01, basis=CH, note="Ah/g, k(Li2S2) fitted 0.0575")),
    ("c14_V_gap_0d_mV", "bound", 1e3 * abs(B7F.state(1.0)["V"] - V7[0]), dict(max=1.0, basis=CH, note="at 1.0 Ah/g")),
    ("c14_end_gap_1d", "bound", abs(R7.q_end - Q7), dict(max=0.01, basis=CH, note="Ah/g, k(Li2S2) fitted 0.0575")),
    ("c14_V_gap_1d_mV", "bound", 1e3 * abs(float(R7.at(R7.volt, 1.0)) - V7[0]), dict(max=1.0, basis=CH, note="at 1.0 Ah/g")),
    ("c14_end_printed_k", "value", B7.q_end, V(5e-3)),
] + [(f"c15_end_{n}", "bound", o.q_end, dict(max=0.9, basis=CH, note="Ah/g, this salt alone in the printed unit"))
     for n, o in zip(list(SAT)[:3], SINGLE)] + [
    ("c16_U1_gap_mV", "bound", 1e3 * abs(u1(RV) - read("5", "U1avg", 1.6)), dict(max=1.0, basis=CH, note="DIGITISED U1,avg at 1.6 Ah/g, 7.6e-5")),
    ("c17_half_K_li2s4", "value", S4_END[0.5], V(5e-3)),
    ("c17_fifth_K_li2s4", "value", S4_END[0.2], V(5e-3)),
]
for name, kind, x, opt in SPEC:
    if kind == "exact":
        claims.exact(name, x, **opt)
    else:
        getattr(claims, kind)(name, float(x), **opt)

# %%
WARM, COLD = Case(temperature=303.15), Case(temperature=293.15)
SEED5 = M.windows(Case(seed=1e-5))
SHORT = dict(v_cut=2.15, tol=2e-3)  # a run that stops after point A
ROWS = {
    "303.15 K in Eq. 21": lambda: {"c1_spread_mV": 1e3 * M.spread(303.15)},
    "K(Li2S) three times as large": lambda: {
        "c2_A_0d_gap": abs(run0(KSP3).point_a() - 0.324), "c2_A": run0(KSP3).point_a(),
        "c2_A_1d_gap": abs(run1(KSP3, **SHORT).point_a() - 0.324)},
    "k as printed, K in mol/L": lambda: {
        "c3_B_0d_gap": abs(run0(K_ONLY).point_b()[0] - 0.409), "c3_B": run0(K_ONLY).point_b()[0]},
    "1-D marched with backward Euler at tolerance 2e-3": lambda: {"c3_B_1d_gap": abs(EULER.point_b()[0] - 0.409)},
    "all four salts in mol/L where the printed unit is under test": lambda: {
        "c4_end_as_printed": o0.q_end, "c4_end_as_printed_value": o0.q_end, "c4_saturation": SAT["Li2S"][1],
        "c15_end_Li2S8": o0.q_end, "c15_end_Li2S4": o0.q_end, "c15_end_Li2S2": o0.q_end},
    "windows at 303.15 K": lambda: {"c5_ksp_low": M.windows(WARM)["ksp"][0]},
    "windows at 293.15 K": lambda: {"c5_ksp_high": M.windows(COLD)["ksp"][1]},
    "initial Li2S 1e-8": lambda: {"c5_k_low": M.windows(Case(seed=1e-8))["k"][0]},
    "initial Li2S 1e-5": lambda: {"c5_k_high": SEED5["k"][1]},
    "A and B known to 0.002 only": lambda: {"c5_width": window_width(a=(0.322, 0.326), b=(0.407, 0.411))},
    "k of Li2S2 instead of Li2S8 times 1000": lambda: {"c5_li2s8_shift": abs(run0(Case(k_factor=factors(li2s2=1000))).q_end - o0.q_end)},
    "bound with 7.6e-5 m3/mol": lambda: {
        "c6_solid_over_bound": FIG_SOLID / M.solid_bound(0.16, M.V_MOL[0], M.V_FIG, dissolved=M.dissolved_sulfur())},
    "bound without the dissolved sulfur": lambda: {"c6_bound": M.solid_bound(0.16, M.V_MOL[0], M.V_MOL[4])},
    "molar volume of Li2S4 for Li2S": lambda: {"c6_volume_ratio": M.V_MOL[2] / M.V_MOL[4]},
    "deposit in both regions": lambda: {
        "c7_six_reads": six_count(replace(CV0, deposit="both"))[0],
        "c9_V_gap_mV": 1e3 * abs(oV.state(1.5)["V"] - float(RV.at(RV.volt, 1.5)))},
    "the other molar volume": lambda: {
        "c8_fall_printed_mV": fall(RV), "c8_fall_gap_1d_mV": abs(fall(R1) - FALL_FIG),
        "c9_separator_0d": o0.state()["eps_sep"], "c9_end_gap": abs(o0.q_end - RV.q_end),
        "c16_U1_gap_mV": 1e3 * abs(u1(R1) - read("5", "U1avg", 1.6))},
    "no loss of area, xi = 0": lambda: {"c8_fall_gap_0d_mV": abs(fall(run0(XI0)) - FALL_FIG)},
    "decades of k instead of the initial Li2S": lambda: {
        "c10_seed_mV": 1e3 * max(VB0 - c["z_k_x0.1_VB"], c["z_k_x10_VB"] - VB0)},
    "one Li+ per Li2S in Eq. 26": lambda: {"c11_balances": balance(run1(Case(gamma_li=1.0), v_cut=2.25, tol=2e-3))},
    "refined run replaced by backward Euler at tolerance 2e-3": lambda: {
        "c12_grid": abs(EULER.point_b()[0] - B1), "c12_step": abs(EULER.point_b()[0] - B1)},
    "equal steps with backward Euler": lambda: {"c12_order": ORD[1]["orders"][-1]},
    "flux with the porosity to the power 2.5": lambda: {
        "c13_profile": profile_ratio(END["m = 2.5"]), "c13_profile_40": profile_ratio(END["m = 2.5"])},
    "k(Li2S2) at the printed 0.05": lambda: {
        "c14_end_gap_0d": abs(B7.q_end - Q7), "c14_V_gap_0d_mV": 1e3 * abs(B7.state(1.0)["V"] - V7[0])},
    "k(Li2S2) of curve a": lambda: {
        "c14_end_gap_1d": abs(RV.q_end - Q7), "c14_V_gap_1d_mV": 1e3 * abs(float(RV.at(RV.volt, 1.0)) - V7[0]),
        "c14_end_printed_k": oc.q_end},
    "K(Li2S4) as printed in mol/L": lambda: {"c17_half_K_li2s4": S4_END[1], "c17_fifth_K_li2s4": S4_END[1]},
}
claims.define_rows(list(ROWS))
print(f"{'changed input':62s} claim: value with the change")
for row, f in ROWS.items():
    hits = [(n, x, claims.breaks(row, n, x)) for n, x in f().items()]
    print(f"{row:62s} " + "; ".join(f"{n}: {x:.4g}{'' if ok else ' (not caught)'}" for n, x, ok in hits))
# the numbers typed in the opening and the README
for literal, name in (("0.324", "c2_A"), ("0.409", "c3_B"), ("0.22", "c4_end_as_printed_value"), ("2.75", "c6_volume_ratio"),
                      ("3.4", "c8_fall_printed_mV")):
    claims.says(literal, name)
assert round(FALL_FIG) == 32
print(f"\nrun time (here {time.time() - T_START:.0f} s; {len(M._RUN0)} 0-D and {len(M._RUN1)} 1-D runs)")

# %% [markdown]
# **What the page does not claim.** Agreement with a measured cell: the paper makes no quantitative comparison, and neither does this page. How the
# printed units or the curves came about. That the second plateau of a real cell is flat. That others did not see the unit. A
# grid-converged thickness of the deposit in the separator. Anything at other currents or during charge.

# %% [markdown]
# ## What pymrm adds
#
# The 1-D model: fifteen coupled fields per cell, migration, five solids that change the porosity, and one Newton system per time
# step. Plainly: the unit, points A and B, the volume and the end of the discharge follow from a 0-D scipy
# script, if one tells it that the deposit forms in the cathode. The 1-D model calculates **where** the deposit forms, and it is
# needed for the profiles of Figs. 3b and 3c.
#
# ## Reuse
#
# 1. **Before you type in a published precipitation table, compute the supersaturation of the start in both units**
#    (`supersaturation`). A cell that is meant to start at rest should not be far above one.
# 2. **Compute the volume that the active material can form** (`solid_bound`) and compare it with the computed or published
#    solid fraction, before looking at any rate constant.
#
# To run another cell, change the fields of `Case`. For a cell model keep the printed molar volume.
# Related pages: `J3.4` and `J3.17` store lithium in particles; `J3.31` and `J3.36` are other lithium electrodes. Here the active
# material itself dissolves, reacts in the liquid and precipitates again, and the porosity changes with it.

# %%
# Other numbers: silver chromate, Ag2CrO4, with K = 1.1e-12 mol3/L3, in 0.1 mol/m3 of Ag+ and 0.05 mol/m3 of chromate
print("supersaturation, K read in mol/L :", f"{M.supersaturation(0.1, 0.05, 1.1e-12, ksp_unit='mol/L'):.3g}")
print("supersaturation, K read in mol/m3:", f"{M.supersaturation(0.1, 0.05, 1.1e-12, ksp_unit='mol/m3'):.3g}")
# an electrode with 20 % sulfur by volume, and with 40 %
for e in (0.20, 0.40):
    b = M.solid_bound(e, 1.239e-4, 2.768e-5)
    print(f"sulfur {e:.2f} of the volume can form {b:.3f} of Li2S; net expansion {b - e:.3f}")
for bad in (lambda: M.supersaturation(-1.0, 1.0, 1.0), lambda: M.solid_bound(1.2, 1e-4, 1e-5)):
    try:
        bad()
    except ValueError as err:
        print("refused:", err)
say("The page does not know how well any of these constants describes a real cell: nearly all are assumed in the paper, and no "
    "measured discharge was compared.")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

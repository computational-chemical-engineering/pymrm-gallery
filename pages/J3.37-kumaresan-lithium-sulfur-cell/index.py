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
# description: "In which unit the printed precipitation constants of a lithium-sulfur cell model return its printed start of precipitation, and which solid volume its later curves correspond to."
# categories: [sec:J, struct:S4, struct:S10, struct:S7, tier:T2, data:tier4]
# date: 2027-01-01
# ---
#
# # Kumaresan, Mikhaylik and White (2008): a lithium-sulfur cell and the units of its precipitation constants
#
# **Catalog ID:** `J3.37` · **Structures:** `S4`, `S10`, `S7` · **Tier:** T2
#
# **To run the lithium-sulfur cell model of Kumaresan, Mikhaylik and White (2008), read the rate constants and
# solubility products of its four lithium salts (Table V) in mol/L, not in mol/m³, and keep the printed molar volumes.**
# At 0.394 A/m² solid Li₂S then starts to form at 0.324 Ah per g of solid sulfur, as the paper prints, and the discharge ends at
# 1.69 Ah/g, against 1.65 in the paper's figure; in the printed units it stops at 0.22 Ah/g. Only to redraw the paper's curves
# after the voltage dip (the small minimum between the two flat stretches), take a molar volume of Li₂S 2.75 times the printed
# one and divide the rate constant of Li₂S by the same factor. This factor is fitted here to the paper's figures, while the
# printed volume is that of the solid; with both changes the discharge ends where the paper's does and the supersaturation with
# Li₂S is largest at 0.409 Ah/g, as the paper prints. All comparisons are with the paper's simulations, not with a measured cell.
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
# Two settings bring the model close to the published voltage and Li₂S curves (Figs. 4 and 5) instead, within 4 mV and
# 0.009 in volume fraction at the points read: a molar volume of Li₂S of 7.6e-5 m³/mol (fitted here, R5; **the larger volume** below) and
# $k$(Li₂S) = 1.0e-5 m⁶ mol⁻² s⁻¹, so that the product of the two stays as printed. Use them to compare with the paper,
# not to model a cell. Every run here takes the flux proportional to the porosity to the power 1.5, unless stated.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.4"  # replaced by the release tag at publication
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
# Neither sulfur nor Li₂S conducts electrons. The cell works because sulfur dissolves: the electrolyte carries dissolved S₈
# and **polysulfides**, chains of two to eight sulfur atoms with two negative charges. A discharge shows two **plateaus**
# (stretches of nearly constant voltage): the first while long chains form, the second while S²⁻ forms and precipitates with
# Li⁺ as Li₂S. Between them lies the **voltage dip**, a local minimum.
#
# The paper explains the dip by slow precipitation: S²⁻ builds up above its solubility until enough Li₂S is
# present to take it up (pp. A580 and A581). That is not questioned here. The page asks whether the printed parameter set
# returns the printed results. The paper prints two points as numbers, in Ah per g of S₈ (p. A580): point A, where
# the product $[\mathrm{Li^+}]^2[\mathrm{S^{2-}}]$ passes the solubility product (0.324), and point B, where the
# supersaturation, and with it S²⁻, is largest (0.409). The voltage dip lies close to B; its position is only drawn (Fig. 5).
#
# Ghaznavi's thesis (Waterloo, 2015) uses this model and reports that "the reported parameters cause the simulation result
# to diverge" (p. 11).

# %% [markdown]
# ## The published model
#
# One space coordinate $x$: lithium at $x = 0$, a porous separator of 9 µm, a porous cathode of 41 µm. The pores hold
# the liquid, whose volume fraction is the **porosity** $\varepsilon$; five solids can take space from it.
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
# **Precipitation (Eq. 27).** A solid grows in proportion to its amount and to the excess of the ionic product:
#
# $$R'_k = k_k\,\varepsilon_k\Big(\prod_i C_i^{\gamma_{ik}} - K_k\Big).$$
#
# The ratio of the product to $K_k$ is here the **supersaturation**: above one the solid grows, below one it dissolves. (The
# paper uses the word for the difference; both peak together.)
# For a lithium salt the product has three concentrations in it: going from mol/L to mol/m³ multiplies $K$ by $10^9$ and $k$
# by $10^{-6}$.
#
# **Flux (Eq. 13).** Diffusion and migration in the field of the liquid potential $\phi_2$:
# $N_i = -D_{i0}\,\varepsilon^{m}\left(\partial C_i/\partial x + z_i \frac{F}{RT} C_i\,\partial\phi_2/\partial x\right)$.
# Read literally, Eq. 13 with $D_i = D_{i0}\varepsilon^{1.5}$ gives $m = 2.5$. With the larger volume of R5, the S₄²⁻
# profile of Fig. 3b inside the cathode corresponds to $m = 1.5$ (R6), which every run uses unless stated. Ghaznavi's
# thesis also has 1.5 in total: the same equation with $b = 0.5$ (p. 16).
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

# %% [markdown]
# ## Parameters and assumptions
#
# Tables II to V are in `model.py`, digit by digit; the paper marks nearly all of them as assumed. In Table V the four
# lithium salts carry the units "m⁶ mol² s⁻¹" for $k$ and "mol³ m⁻⁹" for $K$. Eq. 27 needs m⁶ mol⁻² s⁻¹; "in the printed
# units" means that on this page. The caption of Fig. 7 (p. A582) gives the 9.98e-4 of Li₂S₂, and the 0.05 of curve b, in
# s⁻¹; p. A581 repeats the 0.05 s⁻¹.
#
# **Not found in the paper** (all seven pages and the symbol list searched): the temperature of the simulations, $\sigma$,
# the cut-off voltage, the molar mass used for S₈, and the grid. **CHOSEN** here:
#
# - 298.15 K, inferred from Table III (R1); $\sigma$ = 1 S/m, so large that the solid is at one potential;
# - cut-off 1.9 V (1-D) and 1.8 V (0-D), where the curve is vertical;
# - $M(\mathrm{S_8})$ = 256.52 g/mol; Li⁺ at the start set to exact electroneutrality;
# - the initial volume fractions of Table IV (1e-6 and 1e-7), although p. A578 says that they are zero: with Eq. 27 an
#   absent solid cannot start to grow;
# - step tolerance 5e-4 of the 1-D model (see Validation);
# - all thresholds of the claims, set with values of the same quantities known; the break table shows what each can detect.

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
say("The cathode holds <<g:.2f>> g of solid sulfur per m²: at 0.394 A/m² and sixteen electrons per S₈ "
    "<<h:.1f>> h or <<q:.3f>> Ah/g. A discharge can go about <<x:.1f>> % beyond this, because the sulfur dissolved at the start is discharged too.",
    x=100 * M.dissolved_sulfur() / (8 * M.SOL0_CAT[0] / M.V_MOL[0]), g=LOAD["g"], h=LOAD["hours"], q=LOAD["capacity"])

# %% [markdown]
# ## The data
#
# The curves in Figs. 3 to 7 are the authors' **simulations**, read here from the figures (DIGITISED, tier 4; the
# sidecar gives the reading errors), not measurements. Left out:
# Fig. 1, a measured discharge at room temperature, whose features the paper says the model predicts "qualitatively"
# (p. A581); the concentrations of Fig. 4; V_oc,avg of Fig. 5; curve b of Fig. 6. The paper states:
# "No attempt has been made to do a quantitative comparison between the experimental and simulated discharge profiles." (p. A581).
#
# The 57.7 h of Fig. 3 and the 57.0 h at which the curve of Fig. 4 ends are both taken as the end of the discharge; the
# difference is not explained here.

# %% [markdown]
# ## PyMRM implementation
#
# **1-D model** (`Cell1D`). Each cell has fifteen unknowns: the logarithms of eight concentrations and five solid
# fractions (dissolved S₈ falls below $10^{-15}$ mol/m³), $\phi_2$ and $\phi_1$. The Jacobian is block tridiagonal.
#
# - `construct_grad` and `construct_div` with `nu=0` (Cartesian). Zero gradients at both ends; the currents enter as given
#   face fluxes, $I/F$ of Li⁺ at the lithium and $I$ in the solid at the collector.
# - Face values: the harmonic mean (weighted with the half cells) of $\varepsilon^{m}$, since the porosity jumps at the
#   interface; the arithmetic mean of the concentration in the migration term.
# - `NumJac((n, 15))` for reactions and precipitation, which couple the fields of one cell; the exact Jacobian for the
#   fluxes.
# - BDF2 with variable steps in the stored amounts $\varepsilon C_i$ and $\varepsilon_k$, which conserves sulfur, lithium and charge.
# - 8 + 12 cells, widths growing by 1.25 away from the interface; a smooth floor on the porosity ($\delta = 10^{-3}$).
#
# **0-D route** (`Cell0D`, scipy only). The same laws with one well-mixed liquid over separator and cathode. It shares the
# constants with the 1-D model, but no discretisation. It must be told whether the deposit forms in both regions or in
# the cathode only.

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
RV = run1(CV)  # the larger volume
R25 = run1(replace(CV, transport=2.5))  # Eq. 13 read literally
R25P = run1(replace(C0, transport=2.5))  # the same with the printed volume
RK = run1(replace(CV, keep_kv=False))  # the larger volume with the printed k
R7 = run1(replace(CV, k_factor=factors(li2s2=M.K7B_FIT)))  # curve b of Fig. 7
print("1-D runs, lowest porosity of the grid and largest shift by the floor:")
for _n, _o in (("printed volume", R1), ("larger volume", RV), ("larger, m = 2.5", R25), ("larger, faster Li2S2", R7)):
    print(f"  {_n:22s} {_o.eps_min:.3f}   below 1e-5 (here {_o.floor_shift:.0e})")
    assert _o.floor_shift < 1e-5

# %%
# Numbers calculated by other scripts (see the sidecar) against every function of the page, before the first claim.
# Their rows named B and VB hold the voltage dip, so they are compared with dip().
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
(_b, _vb), _e = o0.dip(), o0.state()
c |= dict(z_A=o0.point_a(), z_B=_b, z_VB=_vb, z_qend=o0.q_end, z_Li_10h=o0.state(hours=10)["c"][0],
          z_Li_14h=o0.state(hours=14)["c"][0], z_S4_14h=o0.state(hours=14)["c"][4], z_as_printed_qend=op.q_end)
c |= {"z_V_0.2": o0.state(0.2)["V"], "z_as_printed_V_0.2": op.state(0.2)["V"]}
K_ONLY = Case(molar_k=(False,) * 4)  # k as printed, K in mol/L
RATE_ONLY = Case(molar_ksp=(False,) * 4)  # k in mol/L, K as printed
c |= {"z_kL_KspSI_B": run0(RATE_ONLY).dip()[0], "z_kL_KspSI_qend": run0(RATE_ONLY).q_end,
      "z_kSI_KspL_A": run0(K_ONLY).point_a(), "z_kSI_KspL_B": run0(K_ONLY).dip()[0]}
for s in (1e-6, 1e-8):
    c[f"z_seed{s:.0e}_B"], c[f"z_seed{s:.0e}_VB"] = run0(Case(seed=s)).dip()
for f in (0.1, 10):
    c[f"z_k_x{f}_B"], c[f"z_k_x{f}_VB"] = run0(Case(k_factor=factors(li2s=f))).dip()
KSP3 = Case(ksp_factor=factors(li2s=3))
c["z_Ksp_x3_A"] = run0(KSP3).point_a()
WIN_DIP = M.windows(C0, feature="dip")
c["z_Ksp_factor_A0.3235"], c["z_Ksp_factor_A0.3245"] = WIN_DIP["ksp"]
c["z_k_factor_B0.4095"], c["z_k_factor_B0.4085"] = WIN_DIP["k"]
c["z_thesis_constants_B"] = run0(Case(**M.THESIS)).dip()[0]
c["z_V7.6e-5_separator_porosity_end"] = oV.state()["eps_sep"]
for tag, o in (("d_", R1), ("d_V7.6e-5_", RV)):
    _pb = o.dip()
    c |= {tag + "A": o.point_a(), tag + "B": _pb[0], tag + "VB": _pb[1], tag + "V1": o.at(o.volt, 1.0),
          tag + "V15": o.at(o.volt, 1.5), tag + "eLi2S": o.sol_cat[-1, 4], tag + "Liend": o.c_cat[-1, 0],
          tag + "epsc": o.eps_cat[-1], tag + "qend": o.q_end, tag + "eLi2Ssep": o.sol_sep[-1, 4]}
S7B, S7F = factors(li2s2=M.K7B), factors(li2s2=M.K7B_FIT)
DISS = factors(s8=0.025)  # curve c of Fig. 6
B7, B7F = run0(replace(CV0, k_factor=S7B)), run0(replace(CV0, k_factor=S7F))
# four d_ rows are met by the 0-D route, which the page uses for these cases
c |= {"d_V7.6e-5_printed_k_B": run0(replace(CV0, keep_kv=False)).dip()[0],
      "d_fig6c_B": run0(Case(k_factor=DISS)).dip()[0],
      "d_fig7b_qend": run0(Case(k_factor=S7B, deposit="cathode")).q_end,
      "d_V7.6e-5_fig7b_qend": B7.q_end, "d_V7.6e-5_fig7b_k0.0575_qend": R7.q_end}
_e = oc.state()
c |= {"c_V7.6e-5_cathode_" + k: v for k, v in dict(
    B=oc.dip()[0], qend=oc.q_end, V1=oc.state(1.0)["V"], V15=oc.state(1.5)["V"], Liend=_e["c"][0],
    eLi2S=_e["cat"][4], epsc=_e["eps_cat"], fig7b_qend=B7.q_end).items()}
c["c_V7.6e-5_cathode_fig7b_k0.0575_qend"] = B7F.q_end
CHECK = assert_check_values(c, page=PAGE)

# %% [markdown]
# ## Results
#
# ### R1. The open-circuit potentials fix the temperature
#
# Table III marks the five sulfide concentrations as "Calculated based on the assumed standard OCPs." If the start is an
# equilibrium, Eq. 21 must give the same potential for all five cathode reactions, and it does at one temperature.

# %%
_T = np.linspace(288.15, 308.15, 401)
_s = np.array([M.spread(t) for t in _T])
say("The five potentials lie within <<a:.2f>> mV of each other at 298.15 K, <<b:.1f>> mV at 293.15 K and <<c:.1f>> mV at 303.15 K; the "
    "smallest spread is at <<t:.2f>> K. So 298.15 K is inferred. Eq. 21 is in mol/L, as the paper asks (p. A578).",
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
say("In the printed units all four salts are supersaturated at the start, and the discharge stops at <<e:.3f>> Ah/g. "
    "Li₂S alone in its printed unit does not stop it early (<<l:.2f>> Ah/g), but then "
    "there is no point A and no dip.\n\n"
    "The paper itself excludes this start: S₈²⁻, S₆²⁻ and S₄²⁻ form in the first 14 h, and \"these sulfide ions do not precipitate\" (p. A579), and \"there is no precipitation reaction during part I of the discharge\" (p. A581). "
    "It adds that Li₂S₈ and Li₂S₄ are included \"for illustration purposes\", and that \"previous experimental studies indicate\" that all lithium sulfides except Li₂S₂ and Li₂S are \"substantially soluble\" (p. A576). "
    "Eq. 41 is printed without the factor 1000 of Eq. 21, "
    "yet Fig. 5 starts at $U_{1,avg}$ = 0: there, too, the concentration is in mol/L. In mol/m³ it would start at <<u:.3f>> V.",
    e=op.q_end, l=SINGLE[3].q_end, u=M.R * 298.15 / M.F * np.log(M.C_REF[0]))

# %% [markdown]
# ### R3. In mol/L the model returns point A, and point B closely

# %%
READINGS = [("k and K in mol/L (taken)", C0), ("as printed", CP), ("k in mol/L, K as printed", RATE_ONLY),
            ("k as printed, K in mol/L", K_ONLY), ("taken, larger volume of R5", CV0)]


def place(o, what):
    """Capacity of point B or of the voltage dip, or None when the curve has none before its end."""
    try:
        return getattr(o, what)()[0]
    except ValueError:
        return None


def line(name, o):
    """One line of the table: points A and B, the voltage dip and the end."""
    v = [o.point_a(), place(o, "point_b"), place(o, "dip")]
    print(f"{name:38s}" + "".join(f"{'none' if x is None else f'{x:.4f}':>9s}" for x in v) + f"{o.q_end:9.3f}")


print(f"{'four lithium salts, Ah/g':38s}{'A':>9s}{'B':>9s}{'dip':>9s}{'end':>9s}")
print(f"{'the paper (dip, end: DIGITISED, Fig. 5)':38s}{0.324:8.3f}{0.409:9.3f}{read('5', 'V minimum')[0, 0]:9.4f}{read('5', 'V end')[0, 0]:9.3f}")
for n, cs in READINGS:
    line(n, run0(cs))
line("taken, 1-D model", R1)
line("taken, larger volume, 1-D model", RV)
A1, B1, A0, B0 = R1.point_a(), R1.point_b()[0], o0.point_a(), o0.point_b()[0]
VD0 = o0.dip()[1]
BV0, BV1 = oc.point_b()[0], RV.point_b()[0]
GAPS = [o.dip()[0] - o.point_b()[0] for o in (o0, R1, oc, RV)]
_h = [(h, o0.state(hours=h)["c"]) for h in (10, 14)]


def saturation(o):
    """Supersaturation with Li2S after the start: the capacities where it rises through one, and its lowest value."""
    t = np.linspace(0, o.t_end, 4001)
    s = 2 * o.sol(t)[0] + o.sol(t)[6] - np.log(o.ksp[4])
    return [float(o.capacity(x)) for x in t[1:][(s[:-1] < 0) & (s[1:] >= 0)]], float(np.exp(s.min()))


AGAIN, LOWEST = saturation(op)[0][-1], saturation(run0(RATE_ONLY))[1]
print("\nbefore the dip, 0-D against the figures (DIGITISED): Li+, S4^2-, S^2- in mol/m3")
for h, cc in _h:
    print(f"  {h} h: {cc[0]:.0f} ({read('3a', 'C_Li', h):.0f}), {cc[4]:.0f} ({read('3b', f'C_S4 {h} h', 20):.0f}), "
          f"{cc[6]:.3g} ({read('3c', f'C_S {h} h', 20):.3g})")
say("A is <<a:.4f>> in both routes; the paper prints 0.324. \"Returns\" means within 0.001 on this page: A rounds to 0.324 with a margin of "
    "only <<m:.0e>> and falls by <<t:.1e>> Ah/g per K. The supersaturation is largest at <<b:.4f>> (0-D) and <<b1:.4f>> (1-D) with the printed volume of Li₂S, <<bg:.4f>> below the printed 0.409, "
    "and at <<bv:.4f>> and <<bv1:.4f>> with the larger volume of R5 and $k$ lowered so that $kV$ stays as printed. The voltage dip follows <<g0:.4f>> to <<g1:.4f>> Ah/g later. Of the "
    "four readings only the one with both constants in mol/L returns A and comes within 0.002 of B.\n\n"
    "In the two rows with $K$ as printed A is \"none\" because the start already lies above $K$(Li₂S). In the row \"as printed\" the product falls below $K$ and passes it again at <<again:.3f>> Ah/g; in the other row the supersaturation is never below <<low:.1f>>. "
    "In the row \"as printed\" B and the dip are \"none\" because that discharge ends before the range searched, 0.25 to 0.55 Ah/g.\n\n"
    "A third number, about 1000 mol/m³ of S₄²⁻ at 14 h (p. A579), agrees neither with Fig. 3b (<<r:.0f>>) nor with the model (<<s:.0f>>).",
    a=A0, b=B0, b1=B1, bg=0.409 - B0, bv=BV0, bv1=BV1, g0=min(GAPS), g1=max(GAPS), m=A0 - 0.3235,
    t=(run0(Case(temperature=293.15)).point_a() - A0) / 5, r=read("3b", "C_S4 14 h", 20), s=_h[1][1][4], again=AGAIN, low=LOWEST)

# %% [markdown]
# **Main figure.** Left, the voltage; right, the supersaturation. Dotted: the printed 0.324 (A) and 0.409 (B).

# %%
fig, (ax, as_) = plt.subplots(1, 2, figsize=(10.6, 4.5), gridspec_kw=dict(width_ratios=(1.7, 1)))
_q, _v = op.curve()
ax.plot(_q, _v, color="C3", lw=2, label=f"units as printed: stops at {op.q_end:.2f} Ah/g")
ax.plot(R1.q, R1.volt, color="C0", lw=2, label="mol/L, printed volume of Li₂S")
ax.plot(RV.q, RV.volt, color="C2", lw=1.5, ls="--", label="mol/L, larger volume, k·V as printed")
_x, _y5 = read("5", "V")
ax.plot(_x, _y5, "ko", ms=5, label="published curve, Fig. 5 (DIGITISED)")
_xd, _yd = read("5", "V minimum")[:, 0]
ax.plot([_xd], [_yd], "ko", ms=5)
ax.plot(*[[w] for w in read("5", "V end")[:, 0]], "ko", ms=5)
ax.annotate("voltage dip", (_xd, _yd - 0.006), (0.47, 2.06), fontsize=9, arrowprops=dict(arrowstyle="->", color="0.3"))
ax.set(xlabel="discharge capacity, Ah per g of S₈", ylabel="cell voltage, V", ylim=(1.9, 2.5), xlim=(0, 1.75),
       title="Discharge at 0.394 A/m²")
ax.legend(fontsize=8.5, loc="upper right")
for o, col, ls, lab in ((R1, "C0", "-", "printed volume"), (RV, "C2", "--", "larger volume")):
    _w = (o.q > 0.3) & (o.q < 0.5)
    as_.plot(o.q[_w], o.c_cat[_w, 0]**2 * o.c_cat[_w, 6] / o.ksp[4], color=col, ls=ls, label=lab)
    as_.plot(*[[w] for w in o.point_b()], "o", color=col, ms=6, mfc="none")
as_.set(xlabel="discharge capacity, Ah per g of S₈", ylabel="supersaturation with Li₂S", xlim=(0.3, 0.5), ylim=(0, 285),
        title="Point B is the maximum (circles)")
as_.legend(fontsize=8.5, loc="center left")
for a, y in ((ax, 2.44), (as_, 262)):
    for x, n in ((0.324, "A"), (0.409, "B")):
        a.axvline(x, color="0.4", ls=":", lw=1)
        a.text(x + (0.008 if a is ax else 0.003), y, n, fontsize=12)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R4. Points A and B test K(Li₂S) and the product kV of Li₂S
#
# A depends on $K$(Li₂S) and B on the product of $k$(Li₂S) and its molar volume. Which constants return the two printed numbers within their rounding?

# %%
LI2S8 = [Case(k_factor=factors(li2s8=0)), Case(k_factor=factors(li2s8=1000)), Case(ksp_factor=factors(li2s8=0.01))]


def shift(cases, ref=C0):
    """Largest change of A, B and the end of the discharge (Ah/g) over a list of cases."""
    f = lambda o: np.array([o.point_a(), o.point_b()[0], o.q_end])  # noqa: E731
    return float(max(np.abs(f(run0(k)) - f(run0(ref))).max() for k in cases))


S4_END = {f: run0(replace(CV0, ksp_factor=factors(li2s4=f))).q_end for f in (1, 0.5, 0.2)}
VR = M.V_MOL[4] / M.V_FIG  # CV0 keeps k V as printed: its k is the printed one times this ratio
WIN, WINV, WIN5 = M.windows(C0), M.windows(CV0), M.windows(replace(CV0, seed=1e-5))
say("- **Li₂S.** A between 0.3235 and 0.3245 needs <<k0:.3f>> to <<k1:.3f>> times the printed digits of $K$ (at 293.15 K at most <<cold:.2f>>). B between 0.4085 and 0.4095 "
    "needs <<r0:.2f>> to <<r1:.2f>> times those of $k$ with the printed volume, and <<q0:.2f>> to <<q1:.2f>> times with the larger volume of R5, which is "
    "<<v0:.2f>> to <<v1:.2f>> times the printed product $kV$. Either way the power of ten is fixed. With the larger volume the model returns the printed product, "
    "not the printed digits of $k$.\n"
    "- **A and B do not test the digits of the other three salts.** Their unit is tested by the end of the discharge (R2). "
    "With the larger volume, half the $K$ of Li₂S₄ ends the discharge at <<h:.3f>> and a fifth at <<f:.3f>> Ah/g, against "
    "the published <<p:.3f>>. Li₂S₂ is tested by Fig. 7 (R7).\n"
    "- **For Li₂S₈ no digit is tested.** Without its precipitation, with 1000 times its $k$, or with a hundredth of its $K$, "
    "A, B and the end move by less than 1e-4 Ah/g (here <<s:.0e>>).\n"
    "- **The initial amount of Li₂S is a weak input.** From 1e-8 to 1e-6 the voltage at the dip moves by <<d0:.1f>> and <<d1:.1f>> mV "
    "per factor of ten, against <<e0:.0f>> and <<e1:.0f>> mV for $k$. With 1e-5 and the larger volume the window of $kV$ ends at <<w5:.2f>> times the printed product.",
    k0=WIN["ksp"][0], k1=WIN["ksp"][1], r0=WIN["k"][0], r1=WIN["k"][1], v0=WINV["k"][0], v1=WINV["k"][1], q0=WINV["k"][0] * VR, q1=WINV["k"][1] * VR, h=S4_END[0.5], f=S4_END[0.2],
    p=read("5", "V end")[0, 0], s=shift(LI2S8), cold=M.windows(Case(temperature=293.15))["ksp"][1], d0=1e3 * (VD0 - c["z_seed1e-08_VB"]),
    d1=1e3 * (c["z_seed1e-06_VB"] - VD0), e0=1e3 * (VD0 - c["z_k_x0.1_VB"]), e1=1e3 * (c["z_k_x10_VB"] - VD0),
    w5=WIN5["k"][1])

# %% [markdown]
# **Two later works** list constants for the same law: Ghaznavi (2015) for this model, and Zhang et al. (2015) for a lumped model
# with one precipitating solid, "obtained from calibrating the model with measured discharge curves" (manuscript p. 6). Zhang et al. also show a run of the Kumaresan model itself (Fig. 1b, p. 15); its parameters
# "were taken from Ghaznavi and Chen", which was not read here.

# %%
print("rate constants in m6 mol-2 s-1, solubility products in mol3 m-9")
print(f"{'':26s}{'printed 2008':>14s}{'mol/L reading':>15s}{'later work':>12s}{'over mol/L':>12s}{'over printed':>14s}")
_k, _K = M.K_RATE, M.K_SP
LATER = [("k Li2S8, Ghaznavi", _k[1], M.MOLAR_K, 1e-11), ("k Li2S4, Ghaznavi", _k[2], M.MOLAR_K, 9.98e-12),
         ("k Li2S2, Ghaznavi", _k[3], M.MOLAR_K, 9.98e-9), ("k Li2S, Ghaznavi", _k[4], M.MOLAR_K, 6.875e-5),
         *[(f"K Li2S x {s:.0e}, Gh. 3.22", _K[4], M.MOLAR_KSP, s * 9.95e-4) for s in (1e7, 3e7, 1e8)],
         ("k Li2S, Zhang et al.", _k[4], M.MOLAR_K, 1.5e-5), ("K Li2S, Zhang et al.", _K[4], M.MOLAR_KSP, 1.0e3)]
for n, p, u, w in LATER:
    print(f"{n:26s}{p:14.3g}{p * u:15.3g}{w:12.3g}{w / (p * u):12.2g}{w / p:14.2g}")
_own = np.array(M.THESIS["ksp_override"])[1:] / _K[1:]
say("Sources: Ghaznavi, Table 2.7 (p. 25, all marked assumed) and Fig. 3.22 (p. 56; the modeled cell could be charged, partly or almost completely, with "
    "$10^7$, $3\\times10^7$ and $10^8$ times its own $K$(Li₂S) of 9.95e-4); Zhang et al., Table 1 (manuscript p. 14), whose molar volume of 2.8e-6 m³/mol is a tenth of "
    "the solid's (B depends on the product of $k$ and this volume). The rate constants of both works, Zhang's $K$ and the $K$ with which Ghaznavi's cell charges lie nearer to the mol/L reading. "
    "Ghaznavi's four $K$ for the discharge do not: they are <<lo:.0f>> to <<hi:.0f>> times the printed numbers, set so that the cell starts at equilibrium (p. 37); "
    "with them the 0-D route has its voltage dip at <<b:.3f>> Ah/g and passes $K$(Li₂S) at the very start, not at 0.324. "
    "So they support the mol/L reading of $k$, and that of $K$(Li₂S) only through Zhang's value and the charging runs. Neither text says that a unit was changed "
    "(pp. 11, 12, 16, 25, 37 and 55 to 58 of the thesis read; both text layers searched). "
    "That the printed digits themselves return the printed points was not found in these two "
    "works; no literature search was made. **Not read:** Ghaznavi and Chen, parts I to III, J. Power Sources; Marinescu et al. (2016).",
    b=c["z_thesis_constants_B"], lo=_own.min(), hi=_own.max())

# %% [markdown]
# ### R5. After the dip: more solid than the sulfur can form at the printed molar volume
#
# The cathode starts with a volume fraction 0.160 of sulfur. If all of it, and all sulfur dissolved in the cell, ends as
# Li₂S in the cathode, the volume fraction follows from the molar volumes alone.

# %%
FIG_SOLID = read("7", "eps_Li2S end curve a", 1.654)
TARGETS = np.array([read("3a", "C_Li", 57.7), FIG_SOLID, read("4", "eps_Li2S", 1.0), read("4", "eps_Li2S", 1.5),
                    read("5", "V", 1.5), read("5", "V end")[0, 0]])
ERRORS = np.array([10, 0.003, 0.003, 0.003, 0.002, 0.003])
V6 = M.volumes_from_reads(CV0, TARGETS)
V6_ERR = np.array([np.ptp([M.volumes_from_reads(CV0, TARGETS + s * ERRORS)[j] for s in (-1, 1)]) / 2 for j in range(6)])
_p0, _pv = M.six_reads(run0(replace(C0, deposit="cathode"))), M.six_reads(oc)
print(f"{'read':24s}{'figure':>9s}{'printed vol.':>13s}{'larger vol.':>12s}{'volume that returns it, m3/mol':>32s}")
for n, t, a, b, v, e in zip(M.SIX_READS, TARGETS, _p0, _pv, V6, V6_ERR):
    print(f"{n:24s}{t:9.4g}{a:13.4g}{b:12.4g}{v:22.3e} +- {e:.0e}")


def u1(o):
    """U1,avg of Eq. 41 at 1.6 Ah/g, V, with the average of Li+ over the separator."""
    return M.R * 298.15 / M.F * float(np.log(o.at(o.c_sep[:, 0], 1.6) / 1000))


def u6(o):
    """U6,avg of Eq. 42 at 1.5 Ah/g, V, with the averages of S2^2- and S^2- over the cathode."""
    s2, s1 = (float(o.at(o.c_cat[:, k], 1.5)) / 1000 for k in (5, 6))
    return M.U_THETA[-1] + M.R * 298.15 / (2 * M.F) * float(np.log(s2 / s1**2))


BNK = run0(replace(CV0, keep_kv=False)).point_b()[0]  # point B with the larger volume and the printed k
RATIO = V6.mean() / M.V_MOL[4]
K_MOVE = max(np.abs(M.volumes_from_reads(replace(CV0, k_factor=factors(li2s=s)), TARGETS) - V6).max() for s in (0.1, 10))
L4 = M.six_reads(run0(replace(CV0, v_li2s=M.V_MOL[2])))
GH323 = 0.289  # Li2S fraction at the end of the discharge, Ghaznavi Fig. 3.23 (p. 56), DIGITISED, error 0.002
say("**The bound is <<b:.4f>>; Figs. 4 and 7 end at <<f:.4f>>**, <<r:.2f>> times as much. Ghaznavi's simulation of the same cathode with the "
    "printed molar volume ends at about <<g:.2f>> as well (thesis, Fig. 3.23, p. 56; DIGITISED, ± 0.002); pp. 55 to 58 do not comment on the difference.\n\n"
    "Each of the six reads is returned by a volume between <<lo:.2f>>e-5 and <<hi:.2f>>e-5 m³/mol (0-D, deposit in the cathode), on average "
    "<<m:.2f>> times the printed value; the page uses 7.6e-5. The first four are one volume "
    "balance. The nearest other volume of Table V, 7.415e-5 of Li₂S₄, is excluded: it gives Li⁺ <<l4:.0f>> against <<li:.0f>> ± <<le:.0f>> mol/m³.\n\n"
    "**The six reads fix the volume, not $k$.** With 0.1 and 10 times $k$ the six volumes move by at most <<km:.2f>>e-5. The product $kV$, kept as printed in the fit itself, "
    "is tested by point B and, more weakly, by $U_{6,avg}$ below.\n\n"
    "**Three further reads.** Point B depends on the product $kV$. The larger volume returns the printed 0.409 only if $k$ is lowered so that $kV$ stays as printed "
    "(<<bv:.4f>>, 1-D <<bw:.4f>>); with the printed $k$ it gives <<nk:.3f>>, farther off than the printed volume (<<bp:.3f>>). So B supports the two settings together, "
    "not the volume alone. The lithium potential $U_{1,avg}$ of Fig. 5 at 1.6 Ah/g is the Li⁺ concentration once more (Eq. 41): "
    "<<u:.4f>> V in the figure, <<uv:.4f>> V in the 1-D model with 7.6e-5 and <<up:.4f>> V with the printed volume. "
    "The potential $U_{6,avg}$ of S₂²⁻/S²⁻ (Eq. 42), which played no part in the choice, contains the other two ions, S₂²⁻ and S²⁻; S²⁻ depends on Li⁺ through the solubility of Li₂S and, weakly, on $k$ (a few mV in this potential). "
    "At 1.5 Ah/g it is <<s:.3f>> V in the figure, <<sv:.3f>> V with the two settings, <<sk:.3f>> V with the larger volume and the printed $k$, and <<sp:.3f>> V with the printed volume (1-D).",
    b=BOUND, f=FIG_SOLID, r=FIG_SOLID / BOUND, g=GH323, lo=V6.min() * 1e5, hi=V6.max() * 1e5, m=RATIO, l4=L4[0], li=TARGETS[0], le=ERRORS[0],
    km=K_MOVE * 1e5, nk=BNK, bv=BV0, bw=BV1, bp=B0, u=read("5", "U1avg", 1.6), uv=u1(RV), up=u1(R1),
    s=read("5", "U6avg", 1.5), sv=u6(RV), sk=u6(RK), sp=u6(R1))
say("**Which volume is physical?** The printed one: with 45.95 g/mol it is <<d:.2f>> g/cm³, close to the density of the solid in handbooks (not in the paper); 7.6e-5 would be "
    "<<e:.2f>> g/cm³. From sulfur to Li₂S the solid expands by <<x0:.0f>> % with the printed volumes and by <<x1:.0f>> % with 7.6e-5; Ghaznavi's thesis has \"∼ 76%\" (p. 12). "
    "Why the published curves correspond to the larger volume is not established here.",
    d=45.95e-6 / M.V_MOL[4], e=45.95e-6 / M.V_FIG, x0=100 * (8 * M.V_MOL[4] / M.V_MOL[0] - 1), x1=100 * (8 * M.V_FIG / M.V_MOL[0] - 1))


def fall(o):
    """Fall of the second plateau between 1.0 and 1.5 Ah/g, mV."""
    if isinstance(o, M.Cell1D):
        return 1e3 * float(o.at(o.volt, 1.0) - o.at(o.volt, 1.5))
    return 1e3 * float(o.state(1.0)["V"] - o.state(1.5)["V"])


FALL_FIG = 1e3 * (read("5", "V", 1.0) - read("5", "V", 1.5))
XI0 = replace(CV0, xi=0.0)
_x, _y5 = read("5", "V")


def misfit(o):
    """Largest distance of a 1-D run from the reads of V (Fig. 5), mV, and of the Li2S fraction (Fig. 4)."""
    xs, ys = read("4", "eps_Li2S")
    return 1e3 * np.abs(o.at(o.volt, _x) - _y5).max(), np.abs(o.at(o.sol_cat[:, 4], xs) - ys).max()


MISV, MISP = misfit(RV), misfit(R1)
say("**How close.** With the larger volume the 1-D model lies within <<a:.1f>> mV of the <<n:d>> reads of the voltage and within <<b:.4f>> of the reads of Li₂S; with the printed volume "
    "up to <<c:.0f>> mV and <<d:.2f>> away. The second plateau falls by <<f:.0f>> mV between 1.0 and 1.5 Ah/g in Fig. 5, by <<v:.1f>> mV with the larger volume and "
    "by <<p:.1f>> mV with the printed one. With $\\xi$ = 0 (no loss of area) and the larger volume it falls by <<x:.1f>> mV (0-D).",
    a=MISV[0], n=len(_x), b=MISV[1], c=MISP[0], d=MISP[1], f=FALL_FIG, v=fall(RV), p=fall(R1), x=fall(run0(XI0)))

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
for o, col, ls, lab in ((R1, "C0", "-", "printed volume"), (RV, "C2", "--", "larger volume")):
    a1.plot(o.q, o.sol_cat[:, 4], color=col, ls=ls, label=lab)
    a2.plot(o.q, o.c_cat[:, 0] / 1000, color=col, ls=ls, label=lab)
a1.plot(*read("4", "eps_Li2S"), "ko", ms=5, label="Fig. 4 (DIGITISED)")
a1.plot(1.654, FIG_SOLID, "ks", ms=5, mfc="none", label="end, Fig. 7 (DIGITISED)")
a1.axhline(BOUND, color="C3", lw=1.5, ls=":")
a1.text(0.03, BOUND + 0.015, f"all sulfur as Li₂S at\nthe printed volume: {BOUND:.2f}", color="C3", fontsize=8.5)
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


def s4_fall(e, x=20.0):
    """S4^2- at ``x`` (um) over that at 33 um: a model profile, or Fig. 3b when ``e`` is None."""
    if e is None:
        return read("3b", "C_S4 57.7 h", x) / read("3b", "C_S4 57.7 h", 33)
    return float(e["s4"](x) / e["s4"](33.0))


P15, P25 = (s4_fall(M.end_profile(o, read("3b", "C_S4 57.7 h", 33))) for o in (R1, R25P))  # printed volume
E15, E25, F20 = END["m = 1.5"], END["m = 2.5"], s4_fall(None)
say("**The 0-D route needs to be told where the deposit forms.** Spread over both regions, the larger volume overfills the separator "
    "(porosity <<n:.2f>> at the end). Kept in the cathode, it ends at <<q0:.4f>> Ah/g with <<v0:.4f>> V at 1.5 Ah/g; the 1-D "
    "model gives <<q1:.4f>> and <<v1:.4f>>. The 1-D model calculates the split: Li₂S fills <<s:.3f>> of the separator, next to the "
    "interface, and <<k:.3f>> of the cathode. The lowest porosity, next to the interface, falls from <<e:.2f>> to <<e4:.2f>> on 40 cells, so it "
    "is no result; the end moves by less than 1e-4 Ah/g (here <<dq:.0e>>).\n\n"
    "**Inside the cathode the end profile of S₄²⁻ tells the two exponents of the flux apart**, with the printed diffusion coefficients and the larger volume. From 20 to 33 µm it falls by a factor "
    "<<rf:.2f>> in Fig. 3b, <<r1:.2f>> in the model with $\\varepsilon^{1.5}$ (<<r4:.2f>> on 40 cells) and <<r2:.1f>> with $\\varepsilon^{2.5}$. With the printed volume it is <<p1:.2f>> with $\\varepsilon^{1.5}$ and <<p2:.2f>> with $\\varepsilon^{2.5}$, so this profile decides the exponent only once R5 has fixed the volume. The limits of this check were chosen after the run. "
    "The fall across the interface does not converge and decides nothing: from 0.6 to 33 µm it is <<i1:.0f>> and <<i4:.0f>> on 20 and 40 cells, 99 and 230 on 60 and 80 in a run outside this notebook "
    "(Fig. 3b: <<fi:.0f>>). The value at 12 µm still changes on 80 cells and is not scored. A, B and the end of the discharge do not tell the two apart.",
    n=oV.state()["eps_sep"], q0=oc.q_end, v0=oc.state(1.5)["V"], q1=RV.q_end, v1=float(RV.at(RV.volt, 1.5)), s=RV.sol_sep[-1, 4],
    k=RV.sol_cat[-1, 4], e=RV.eps_min, e4=RV40.eps_min, dq=abs(RV40.q_end - RV.q_end), rf=F20, r1=s4_fall(E15), r2=s4_fall(E25), r4=s4_fall(E40), p1=P15, p2=P25,
    i1=s4_fall(E15, 0.6), i4=s4_fall(E40, 0.6), fi=s4_fall(None, 0.6))

fig, ax = plt.subplots(figsize=(6.8, 4.0))
_x = np.linspace(RV.x_c[0] * 1e6, RV.x_c[-1] * 1e6, 300)
ax.semilogy(_x, END["m = 1.5"]["s4"](_x), color="C2", label="model, flux $\\propto\\varepsilon^{1.5}$")
ax.semilogy(_x, END["m = 2.5"]["s4"](_x), color="C1", ls="--", label="model, flux $\\propto\\varepsilon^{2.5}$ (Eq. 13 literally)")
ax.semilogy(_xs, _s4, "ko", ms=5, label="Fig. 3b (DIGITISED)")
ax.axvline(9, color="0.5", ls=":")
ax.text(1.0, 4e-4, "separator", color="0.4", fontsize=9)
ax.text(10.0, 4e-4, "cathode", color="0.4", fontsize=9)
ax.set(xlabel="distance from the lithium, µm", ylabel="S₄²⁻, mol/m³", ylim=(3e-4, 1), title="End of the discharge, larger volume of Li₂S")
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
say("**Fig. 7, faster Li₂S₂.** With the larger volume and the printed 0.05 the model ends at <<a:.2f>> Ah/g and the figure at <<f:.3f>>. A $k$(Li₂S₂) 15 % higher, "
    "0.0575, returns the end and the four other reads within <<dv:.1f>> mV and <<de:.3f>> (0-D). The 0.0575 is this page's fit, "
    "not a value of the paper; no other constant was tried. With the printed "
    "volume the printed 0.05 ends at <<p:.2f>> Ah/g.\n\n"
    "**Fig. 6, slower dissolution of sulfur.** With $k$(S₈) = 0.025 s⁻¹ the voltage dip moves to <<c0:.4f>> Ah/g (printed volume) or <<c1:.4f>> (larger volume); curve c of the figure has it at <<cf:.4f>>.",
    dv=max(1e3 * abs(B7F.state(x)["V"] - v) for x, v in zip((1.0, 1.19), V7)),
    de=max(abs(B7F.state(x)["cat"][4] - v) for x, v in zip((1.0, 1.19), E7)),
    a=B7.q_end, f=Q7, p=c["d_fig7b_qend"], c0=c["d_fig6c_B"], c1=run0(replace(CV0, k_factor=DISS)).dip()[0],
    cf=read("6", "V minimum curve c")[0, 0])

# %% [markdown]
# ## Validation
#
# Two routes that share only the constants and the rate laws, 0-D and 1-D, agree on A and B within 0.001 Ah/g. The
# 80 numbers of `data/check_values.csv` come from other scripts; the author of the page had seen one of them, so they guard
# the transcription, not the method.

# %%
STEP = run1(CV, tol=1.25e-4)
EULER = run1(CV, tol=2e-3, order=1)
LADDER = (20, 40, 80, 160)
ORD = {k: observed_orders(lambda n: M.march_fixed(R1, 13.0, 66.0, n, k), LADDER) for k in (2, 1)}
BAL = R1.balances()
print(f"{'B with the larger volume, Ah/g':44s}{'1-D':>9s}   steps")
for n, o in (("page (20 cells, tolerance 5e-4)", RV), ("40 cells", RV40), ("tolerance 1.25e-4", STEP),
             ("backward Euler, tolerance 2e-3", EULER)):
    print(f"{n:44s}{o.point_b()[0]:9.5f}   (here {o.info['steps']})")
print(f"{'0-D route':44s}{BV0:9.5f}")
print("\nvoltage 66 min after the state nearest to 13 h (close to the dip), equal steps")
for k, n in ((2, "BDF2"), (1, "backward Euler")):
    print(f"  {n:15s}" + " ".join(f"{float(v):.5f}" for v in ORD[k]["values"]) + "   orders (from three levels) "
          + " ".join(f"{x:.2f}" for x in ORD[k]["orders"]) + f"   limit {float(ORD[k]['extrapolated']):.5f} V")
print(f"  0-D route at the dip: {VD0:.5f} V")
say("**Balances (identities: they test the coding only).** Sulfur, lithium and the net charge close to less than 1e-9 "
    "relative (here <<s:.0e>>, <<l:.0e>>, <<c:.0e>>).", s=BAL["sulfur"], l=BAL["lithium"], c=BAL["charge"])
say("**Rules that changed.** The first rule for this page, written before any run, asked that the printed volume return the end within 0.02 Ah/g "
    "and a Li₂S fraction of 0.77 ± 0.02. Both fail: <<q:.3f>> against <<g:.3f>> Ah/g and <<e:.2f>> against <<f:.2f>>. The larger volume was introduced after that and fitted to the six reads of R5; its limits, like those of the profile check in R6 and of the order of the time scheme, were set with the results known. Point B was first scored on the voltage dip; "
    "after the first run this was changed to the paper's definition, the largest supersaturation.",
    q=R1.q_end, g=read("5", "V end")[0, 0], e=R1.sol_cat[-1, 4], f=FIG_SOLID)

# %% [markdown]
# ### Claims and break table
#
# The break table changes one input at a time and shows that the check notices.

# %%
CH = "chosen"
IN6 = (7.5e-5, 7.75e-5)


def six_count(case):
    """How many of the six reads are returned by a volume inside the window, and the distance to its nearer edge."""
    v = M.volumes_from_reads(case, TARGETS)
    gap = np.minimum(v - IN6[0], IN6[1] - v)
    return int((gap > 0).sum()), float(np.abs(gap).min() * 1e5)


def window_width(**kw):
    """Widest of the two factor windows of R4, with the larger volume."""
    w = M.windows(CV0, **kw)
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
    ("c3_B_larger_0d_gap", "bound", abs(BV0 - 0.409), dict(max=1e-3, basis=CH, note="Ah/g, printed 0.409; larger volume")),
    ("c3_B_larger_1d_gap", "bound", abs(BV1 - 0.409), dict(max=1e-3, basis=CH, note="Ah/g, printed 0.409; larger volume")),
    ("c3_B_larger", "value", BV0, V(1e-3)),
    ("c3_B_larger_printed_k", "value", BNK, V(1e-3)),
    ("c3_B", "value", B0, V(1e-3)),
    ("c3_B_gap", "value", 0.409 - B0, V(0.1)),
    ("c4_end_as_printed", "bound", op.q_end, dict(max=0.3, basis=CH, note="Ah/g; the published end is 1.654")),
    ("c4_end_as_printed_value", "value", op.q_end, V(5e-3)),
    ("c4_end_taken", "value", o0.q_end, V(2e-3)),
    ("c4_saturation", "bound", SAT["Li2S"][0], dict(min=10.0, basis=CH, note="Li2S at t = 0, K as printed")),
    ("c5_ksp_low", "bound", WIN["ksp"][0], dict(max=1.0, basis=CH, note="factor on K(Li2S) for A = 0.3235")),
    ("c5_ksp_high", "bound", WIN["ksp"][1], dict(min=1.0, basis=CH, note="factor on K(Li2S) for A = 0.3245")),
    ("c5_k_low", "bound", WINV["k"][0], dict(max=1.0, basis=CH, note="factor on the printed k V of Li2S for B = 0.4095, larger volume")),
    ("c5_k_high", "bound", WINV["k"][1], dict(min=1.0, basis=CH, note="factor on the printed k V of Li2S for B = 0.4085, larger volume")),
    ("c5_k_high_printed", "bound", WIN["k"][1], dict(max=1.0, basis=CH, note="the same with the printed volume: 1 is outside")),
    ("c5_width", "bound", window_width(), dict(max=0.15, basis=CH, note="widest of the two windows")),
    ("c5_li2s8_shift", "bound", shift(LI2S8), dict(max=1e-4, basis=CH, note="Ah/g; k of Li2S8 x 0 and x 1000, K x 0.01")),
    ("c6_solid_over_bound", "bound", FIG_SOLID / BOUND, dict(min=2.5, basis=CH, note="DIGITISED 0.7715 over the sulfur bound")),
    ("c6_bound", "value", BOUND, V(1e-6)),
    ("c6_volume_ratio", "value", RATIO, V(5e-3)),
    ("c7_six_reads", "exact", SIX[0], dict(margin=SIX[1], min_margin=0.01, note="reads inside 7.5e-5 to 7.75e-5 m3/mol; margin in 1e-5 m3/mol")),
    ("c8_fall_printed_mV", "bound", fall(R1), dict(max=6.0, basis=CH, note="1-D, printed volume")),
    ("c8_fall_gap_1d_mV", "bound", abs(fall(RV) - FALL_FIG), dict(max=3.0, basis=CH, note="against the DIGITISED fall, larger volume")),
    ("c8_fall_gap_0d_mV", "bound", abs(fall(oc) - FALL_FIG), dict(max=3.0, basis=CH, note="the same, 0-D route")),
    ("c9_separator_0d", "bound", oV.state()["eps_sep"], dict(max=0.0, basis=CH, note="porosity at the end, deposit in both regions")),
    ("c9_end_gap", "bound", abs(oc.q_end - RV.q_end), dict(max=3e-3, basis=CH, note="Ah/g, 0-D cathode deposit against 1-D")),
    ("c9_V_gap_mV", "bound", 1e3 * abs(oc.state(1.5)["V"] - float(RV.at(RV.volt, 1.5))), dict(max=3.0, basis=CH, note="at 1.5 Ah/g, 0-D cathode deposit against 1-D")),
    ("c10_seed_mV", "bound", 1e3 * max(VD0 - c["z_seed1e-08_VB"], c["z_seed1e-06_VB"] - VD0), dict(max=7.0, basis=CH, note="V at the dip per decade of the initial Li2S")),
    ("c11_balances", "bound", balance(R1), dict(max=1e-9, basis="identity", note="sulfur, lithium, net charge")),
    ("c12_grid", "bound", abs(RV40.point_b()[0] - BV1), dict(max=5e-4, basis=CH, note="B, 40 against 20 cells, Ah/g; insensitive: its row changes the time scheme, not the grid")),
    ("c12_step", "bound", abs(STEP.point_b()[0] - BV1), dict(max=5e-4, basis=CH, note="B, tolerance / 4, Ah/g")),
    ("c12_order", "bound", ORD[2]["orders"][-1], dict(min=1.7, max=2.2, basis="theory", note="BDF2, finest three levels; window set after the run")),
    ("c13_profile", "bound", s4_fall(E15) / F20, dict(min=0.85, max=1.15, basis=CH, note="S4(20 um)/S4(33 um), model over DIGITISED Fig. 3b; limits chosen after the run")),
    ("c14_end_gap_0d", "bound", abs(B7F.q_end - Q7), dict(max=0.01, basis=CH, note="Ah/g, k(Li2S2) fitted 0.0575")),
    ("c14_V_gap_0d_mV", "bound", 1e3 * abs(B7F.state(1.0)["V"] - V7[0]), dict(max=1.0, basis=CH, note="at 1.0 Ah/g")),
    ("c14_end_gap_1d", "bound", abs(R7.q_end - Q7), dict(max=0.01, basis=CH, note="Ah/g, k(Li2S2) fitted 0.0575")),
    ("c14_V_gap_1d_mV", "bound", 1e3 * abs(float(R7.at(R7.volt, 1.0)) - V7[0]), dict(max=1.0, basis=CH, note="at 1.0 Ah/g")),
    ("c14_end_printed_k", "value", B7.q_end, V(5e-3)),
    ("c14_end_printed_volume", "value", c["d_fig7b_qend"], V(5e-3)),
] + [(f"c15_end_{n}", "bound", o.q_end, dict(max=0.9, basis=CH, note="Ah/g, this salt alone in the printed unit"))
     for n, o in zip(list(SAT)[:3], SINGLE)] + [
    ("c16_U1_gap_mV", "bound", 1e3 * abs(u1(RV) - read("5", "U1avg", 1.6)), dict(max=1.0, basis=CH, note="DIGITISED U1,avg at 1.6 Ah/g, larger volume")),
    ("c19_U6_gap_mV", "bound", 1e3 * abs(u6(RV) - read("5", "U6avg", 1.5)), dict(max=3.0, basis=CH, note="DIGITISED U6,avg at 1.5 Ah/g, larger volume, k V as printed")),
    ("c18_V_misfit_mV", "bound", MISV[0], dict(max=4.0, basis=CH, note="largest distance to the reads of V in Fig. 5, larger volume")),
    ("c18_solid_misfit", "bound", MISV[1], dict(max=0.009, basis=CH, note="largest distance to the reads of Li2S in Fig. 4, larger volume")),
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
KP0, KPV = (run0(replace(x, molar_k=(False,) * 4)).point_b()[0] for x in (C0, CV0))
SHORT = dict(v_cut=2.15, tol=2e-3)  # a run that stops after point A
ROWS = {
    "303.15 K in Eq. 21": lambda: {"c1_spread_mV": 1e3 * M.spread(303.15)},
    "K(Li2S) three times as large": lambda: {
        "c2_A_0d_gap": abs(run0(KSP3).point_a() - 0.324), "c2_A": run0(KSP3).point_a(),
        "c2_A_1d_gap": abs(run1(KSP3, **SHORT).point_a() - 0.324)},
    "k as printed, K in mol/L": lambda: {
        "c3_B": KP0, "c3_B_gap": 0.409 - KP0, "c3_B_larger_0d_gap": abs(KPV - 0.409), "c3_B_larger": KPV},
    "larger volume with the printed k": lambda: {"c3_B_larger": BNK, "c3_B_larger_0d_gap": abs(BNK - 0.409),
        "c19_U6_gap_mV": 1e3 * abs(u6(RK) - read("5", "U6avg", 1.5))},
    "k lowered with the larger volume (k V as printed)": lambda: {"c3_B_larger_printed_k": BV0},
    "1-D marched with backward Euler at tolerance 2e-3": lambda: {
        "c3_B_larger_1d_gap": abs(EULER.point_b()[0] - 0.409), "c12_grid": abs(EULER.point_b()[0] - BV1), "c12_step": abs(EULER.point_b()[0] - BV1)},
    "all four salts in mol/L where the printed unit is under test": lambda: {
        "c4_end_as_printed": o0.q_end, "c4_end_as_printed_value": o0.q_end, "c4_saturation": SAT["Li2S"][1],
        "c15_end_Li2S8": o0.q_end, "c15_end_Li2S4": o0.q_end, "c15_end_Li2S2": o0.q_end},
    "all four salts in the printed unit": lambda: {"c4_end_taken": op.q_end},
    "sensitivity: windows at 303.15 K": lambda: {"c5_ksp_low": M.windows(WARM)["ksp"][0]},
    "sensitivity: windows at 293.15 K": lambda: {"c5_ksp_high": M.windows(COLD)["ksp"][1]},
    "initial Li2S 1e-8": lambda: {"c5_k_low": M.windows(replace(CV0, seed=1e-8))["k"][0]},
    "initial Li2S 1e-5": lambda: {"c5_k_high": WIN5["k"][1]},
    "voltage dip in the place of point B": lambda: {"c5_k_high_printed": WIN_DIP["k"][1]},
    "A and B known to 0.002 only": lambda: {"c5_width": window_width(a=(0.322, 0.326), b=(0.407, 0.411))},
    "k of Li2S2 instead of Li2S8 times 1000": lambda: {"c5_li2s8_shift": abs(run0(Case(k_factor=factors(li2s2=1000))).q_end - o0.q_end)},
    "bound with 7.6e-5 m3/mol": lambda: {
        "c6_solid_over_bound": FIG_SOLID / M.solid_bound(0.16, M.V_MOL[0], M.V_FIG, dissolved=M.dissolved_sulfur())},
    "bound without the dissolved sulfur": lambda: {"c6_bound": M.solid_bound(0.16, M.V_MOL[0], M.V_MOL[4])},
    "sensitivity: deposit in both regions": lambda: {
        "c6_volume_ratio": M.volumes_from_reads(replace(CV0, deposit="both"), TARGETS).mean() / M.V_MOL[4],
        "c7_six_reads": six_count(replace(CV0, deposit="both"))[0],
        "c9_V_gap_mV": 1e3 * abs(oV.state(1.5)["V"] - float(RV.at(RV.volt, 1.5)))},
    "sensitivity: the other molar volume": lambda: {
        "c18_V_misfit_mV": MISP[0], "c18_solid_misfit": MISP[1],
        "c8_fall_printed_mV": fall(RV), "c8_fall_gap_1d_mV": abs(fall(R1) - FALL_FIG),
        "c9_separator_0d": o0.state()["eps_sep"], "c9_end_gap": abs(o0.q_end - RV.q_end),
        "c16_U1_gap_mV": 1e3 * abs(u1(R1) - read("5", "U1avg", 1.6)),
        "c19_U6_gap_mV": 1e3 * abs(u6(R1) - read("5", "U6avg", 1.5))},
    "no loss of area, xi = 0": lambda: {"c8_fall_gap_0d_mV": abs(fall(run0(XI0)) - FALL_FIG)},
    "decades of k instead of the initial Li2S": lambda: {
        "c10_seed_mV": 1e3 * max(VD0 - c["z_k_x0.1_VB"], c["z_k_x10_VB"] - VD0)},
    "one Li+ per Li2S in Eq. 26": lambda: {"c11_balances": balance(run1(Case(gamma_li=1.0), v_cut=2.25, tol=2e-3))},
    "equal steps with backward Euler": lambda: {"c12_order": ORD[1]["orders"][-1]},
    "flux with the porosity to the power 2.5": lambda: {"c13_profile": s4_fall(E25) / F20},
    "k(Li2S2) at the printed 0.05": lambda: {
        "c14_end_gap_0d": abs(B7.q_end - Q7), "c14_V_gap_0d_mV": 1e3 * abs(B7.state(1.0)["V"] - V7[0])},
    "k(Li2S2) of curve a": lambda: {
        "c14_end_gap_1d": abs(RV.q_end - Q7), "c14_V_gap_1d_mV": 1e3 * abs(float(RV.at(RV.volt, 1.0)) - V7[0]),
        "c14_end_printed_k": oc.q_end, "c14_end_printed_volume": run0(replace(C0, deposit="cathode")).q_end},
    "K(Li2S4) as printed in mol/L": lambda: {"c17_half_K_li2s4": S4_END[1], "c17_fifth_K_li2s4": S4_END[1]},
}
claims.define_rows(list(ROWS))
print(f"{'changed input':62s} claim: value with the change")
for row, f in ROWS.items():
    hits = [(n, x, claims.breaks(row, n, x)) for n, x in f().items()]
    print(f"{row:62s} " + "; ".join(f"{n}: {x:.4g}{'' if ok else ' (not caught)'}" for n, x, ok in hits))
# the numbers typed in the opening and the README
for literal, name in (("0.324", "c2_A"), ("0.409", "c3_B_larger"), ("0.407", "c3_B"), ("0.22", "c4_end_as_printed_value"), ("1.69", "c4_end_taken"),
                      ("2.75", "c6_volume_ratio"), ("below 4", "c18_V_misfit_mV"), ("below 0.009", "c18_solid_misfit")):
    claims.says(literal, name)
print(f"\nrun time (here {time.time() - T_START:.0f} s; {len(M._RUN0)} 0-D and {len(M._RUN1)} 1-D runs)")

# %% [markdown]
# **Not claimed:** how the printed units or the curves came about, how flat the second plateau of a real cell is, and anything
# at other currents or during charge.

# %% [markdown]
# ## What pymrm adds
#
# The 1-D model: fifteen coupled fields per cell, migration, five solids that change the porosity, and one Newton system per time
# step. It calculates **where** the deposit forms and is needed for the profiles of Figs. 3b and 3c. The unit, points A and
# B, the volume and the end of the discharge also follow from a 0-D scipy script that is told that the deposit forms in the
# cathode. That mass transport hardly changes the predictions of this model is in Zhang et al. (2015, manuscript p. 3), who cite
# Ghaznavi and Chen for it: "mass transport does not have a significant impact on predictions of the Kumaresan model unless ionic
# diffusion coefficients are reduced by more than an order of magnitude".
#
# ## Reuse
#
# 1. **Before you type in a published precipitation table, compute the supersaturation of the start in both units**
#    (`supersaturation`). For a cell that starts at rest a value far above one excludes a unit; a value below one does not
#    confirm it. Give concentrations always in mol/m³: `ksp_unit` concerns $K$ only.
# 2. **Compute the volume that the active material can form** (`solid_bound`; molar volumes per mole of S₈ and of product; add
#    the sulfur already dissolved with `dissolved`, otherwise the number is no bound; `dissolved` is in mol of product per m³ of electrode, not per m³ of liquid) and compare it with the solid fraction
#    in the cathode.
#
# `Case` holds the current, the temperature, the precipitation constants and the volume of Li₂S. For a cell with another
# thickness, porosity, sulfur fraction or electrolyte, edit the constants of Tables III and IV at the top of `model.py`;
# setting them from outside does not reach the sulfur load. `point_b` and `dip` search from 0.25 to 0.55 Ah/g and stop when
# they find two; give a narrower range then, for example `point_b(0.25, 0.5)`. Keep the printed molar volume.
# Related pages: `J3.4`, `J3.17`, `J3.31` and `J3.36`, other lithium cells.

# %%
# Other numbers: silver chromate, Ag2CrO4, with the handbook value K = 1.1e-12 mol3/L3, in 0.1 mol/m3 of Ag+ and 0.05 mol/m3 of chromate
print("supersaturation, K read in mol/L :", f"{M.supersaturation(0.1, 0.05, 1.1e-12, ksp_unit='mol/L'):.3g}")
print("supersaturation, K read in mol/m3:", f"{M.supersaturation(0.1, 0.05, 1.1e-12, ksp_unit='mol/m3'):.3g}")
# an electrode with 20 % sulfur by volume, and with 40 %
for e in (0.20, 0.40):
    b = M.solid_bound(e, 1.239e-4, 2.768e-5)
    print(f"sulfur {e:.2f} of the volume can form {b:.3f} of Li2S; net expansion {b - e:.3f}")
for bad in (lambda: M.supersaturation(-1.0, 1.0, 1.0), lambda: M.solid_bound(0.2, 123.9, 27.68)):  # the second in cm3/mol
    try:
        bad()
    except ValueError as err:
        print("refused:", err)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

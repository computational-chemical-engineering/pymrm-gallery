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
# ---

# %% [markdown]
# ---
# title: "Jess and Kern (2009): runaway limit of a fixed-bed Fischer-Tropsch tube"
# description: "Whether the cooled iron-catalyst Fischer-Tropsch tube Jess and Kern state gives their printed runaway limits of 247 C (two-dimensional model) and 255 C (one-dimensional model), how far the radial conductivity, the inner wall coefficient and the pellet diffusivity move the two-dimensional limit, and how the pellet diffusivity of Post et al. (1989) compares with the one the paper uses."
# categories: [sec:D, struct:S6, struct:S2, tier:T1, data:tier6, phase:gas-solid]
# date: 2026-11-30
# ---
#
# # Jess and Kern (2009): runaway limit of a fixed-bed Fischer-Tropsch tube
#
# **Catalog ID:** `D3.7` · **Structures:** `S6` (steady 2-D tube, radial conduction and a
# wall in series), `S2` (1-D tube as an initial-value problem) · **Tier:** T1
#
# **For the Fischer-Tropsch tube of Jess and Kern (2009), the one-dimensional model puts the
# runaway limit only about 3 K higher than the two-dimensional one, not the 8 K that the paper
# prints.** Rebuilt from the paper's equations and its Table 1, with the heats of reaction taken per
# mole of H₂ and the wall term of the 1-D heat balance as a loss, the limits of the cooling temperature are 249 °C
# (2-D) and 252 °C (1-D), taken where the axial maximum reaches 450 °C; the paper's own Fig. 8,
# read in the same way, gives the same difference. Its text gives 247 and 255 °C. The operating
# point, 224 °C, is set by the allowed maximum of 250 °C and lies more than 20 K below both
# limits, while the paper calls the reactor very sensitive above about 245 °C. Nothing here is
# compared with measured reactor temperatures.
#
# Jess and Kern model one cooled tube of a multi-tubular reactor on an iron catalyst with
# effective (pore-diffusion limited) kinetics and print: "The two-dimensional model leads to a
# critical cooling temperature of 247 °C, whereas the one-dimensional model leads to 255 °C"
# (p. 1170). They advise that the two-dimensional model "should be preferred" if all heat
# transfer data are available. This page checks both models against printed numbers at the
# operating point, locates both limits on one definition, measures how far the radial conductivity,
# the inner wall coefficient and the pellet diffusivity move the 2-D limit, and compares the
# pellet diffusivity with that of Post et al. (1989).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D3.7-jess-kern-ft-multitubular-runaway"  # equals the page directory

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
# Imports. pymrm contributes the 2-D tube (construct_convflux_upwind, construct_grad,
# construct_div, NumJac, newton) and the checks (find_roots, observed_orders); the 1-D numbers
# are scipy's march (Radau, LSODA for the critical roots), with the 1-D pymrm tube as their
# second route; the closed forms are numpy (closed_forms.py).
import contextlib
import io
import re
import time
from dataclasses import dataclass, field, replace
from decimal import Decimal

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import find_roots, observed_orders
from scipy.interpolate import CubicSpline
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_forms as cf
from closed_forms import TK, one_root
from model import (FTTube, Kinetics, critical_tc, critical_tc_march, march_1d, regrid,
                   tube_hot_spot)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# Fixed-bed Fischer-Tropsch reactors are bundles of a few thousand narrow tubes in boiling
# water. The main FT reaction releases about 150 kJ per mol of CO. Jess and Kern chose 250 C
# as the maximum allowable bed temperature, because the iron catalyst starts to deactivate by
# sintering at about 260 C (p. 1170). They give the runaway limit as a critical cooling
# temperature (with the inlet at the cooling temperature) and find it 8 K lower with radial
# conduction resolved than with a lumped overall coefficient. In the paper the operating point
# (224 C) is set by the 250 C maximum, not by a runaway limit, and the text calls the reactor
# very sensitive above a cooling temperature of about 245 C (p. 1170); the two limits say how
# far the operating point is from runaway. The question here is whether the model they state gives those limits and that gap, and what
# else of the same size moves the limit.
#
# The page does not repeat `D1.1` (Froment's generic 2-D rung and the lumping identity),
# `D2.2` and `D2.3` (runaway criteria), `D3.5` (an ethylene oxide tube), `C2.7` and `F2.3`
# (cobalt rate laws and a slurry column). New here are the water-inhibited iron kinetics with
# shift and methanation, a wall in series, a printed 1-D against 2-D runaway comparison put to
# the test, and a comparison with the pellet diffusivity of Post et al.

# %% [markdown]
# ## The published model
#
# Effective H2 rates per kg of catalyst (eqs 13-15, p. 1166). The paper specifies fully
# developed pore diffusion for a 3 mm particle at T > 220 °C (p. 1167) and also gives
# T > 230 °C for the eq 13 approximation:
#
# $$r_{FT} = \frac{k_{FT}\,c_{H_2}}{1 + 1.6\,c_{H_2O}/c_{CO}},\quad k_{FT} = 5.1\,e^{-52000/RT};\qquad
# r_M = k_M c_{H_2},\quad k_M = 27.3\,e^{-70000/RT};\qquad r_S = k_S c_{H_2O},\quad k_S = 155\,e^{-70000/RT}$$
#
# The $k_i$ are in m3/(kg s), and the $r_i$ are in mol H2/(kg catalyst s), with $r_S$ the rate of
# H2 formation by the shift. Mass balances with constant
# superficial velocity, no dispersion of mass (p. 1168), and the stoichiometry of eqs 1-3 per
# mol of H2 (only the H2 balance, eq 20, is printed):
#
# $$-u_s\frac{dc_{H_2}}{dz} = \rho_b(r_{FT} + r_M - r_S),\quad
# -u_s\frac{dc_{CO}}{dz} = \rho_b\left(\tfrac{r_{FT}}{2} + \tfrac{r_M}{3} + r_S\right),\quad
# u_s\frac{dc_{H_2O}}{dz} = \rho_b\left(\tfrac{r_{FT}}{2} + \tfrac{r_M}{3} - r_S\right),$$
# $$u_s\frac{dc_{CO_2}}{dz} = \rho_b r_S,\qquad u_s\frac{dc_{CH_4}}{dz} = \rho_b\tfrac{r_M}{3}.$$
#
# The 2-D heat balance (eq 22) and its wall (eqs 23-26):
#
# $$\rho_{mol}c_p u_s\frac{\partial T}{\partial z} = \lambda_{rad}\left(\frac{\partial^2 T}{\partial r^2}
# + \frac{1}{r}\frac{\partial T}{\partial r}\right) + \rho_b\sum_i(-\Delta_R H_i)\,r_i,\qquad
# -\lambda_{rad}\frac{\partial T}{\partial r}\Big|_R = \alpha_{W,int}(T_{W,int,1} - T_{W,int,2}) = U_{wall}(T_{W,int,2} - T_{cool}),$$
#
# so the bed sees $h_w = (1/\alpha_{W,int} + 1/U_{wall})^{-1}$ with
# $U_{wall} = (d_{wall}/\lambda_{wall} + 1/\alpha_{W,ex})^{-1}$. In the 1-D model, eq 27 gives
# $U_{overall} = (d_R/(8\lambda_{rad}) + 1/\alpha_{W,int} + d_{wall}/\lambda_{wall}
# + 1/\alpha_{W,ex})^{-1}$. The page uses the sign-corrected cooling term
# $4U_{overall}(T_{cool} - T)/d_R$ in eq 28.
#
# | symbol | code | meaning |
# |---|---|---|
# | $c_i$, $T$ | fields 0-4, 5 | H2, CO, H2O, CO2, CH4 (mol/m3), temperature (K) |
# | $k_{FT}, k_M, k_S$ | `cf.k_ft`, `cf.k_m`, `cf.k_s` | eqs 13-15 |
# | $h_w$, $U_{wall}$, $U_{overall}$ | `cf.h_wall`, `cf.u_wall`, `cf.u_overall` | eqs 25-27 |
# | $T_c^*$ | `critical_tc` | cooling temperature at which the axial maximum reaches a ceiling |
#
# **Readings the page has to make** (the break table varies the heat basis, inlet
# concentration, cooling sign and wall thickness, among other inputs): A1, the page uses heats
# per mol of H2 ($-76$, $-68.67$, $-41$ kJ) in eq 22 to match the rate basis; the 1-D break row
# substitutes the printed per-reaction heats at 224 C. A3, constant
# $\rho_{mol}$ = 563 mol/m3 at the inlet as in Table 1, against $p/(RT_{in})$. M1, eq 28 is
# printed with $+U_{overall}4(T - T_{cool})/d_R$, which heats a hot bed; the page uses the loss
# $4U_{overall}(T_{cool} - T)/d_R$. A2, "8.800" in eq 6 is 8800 J/mol. A5, $R$ = 8.314
# J/(mol K) (not printed). A6, $T_{in} = T_{cool}$ (figure captions). A7,
# $d_{wall}$ = (5.6 - 4.6)/2 cm. A8, the paper states no runaway criterion in its text; Fig. 8 marks
# $T_{ignition}$ by a dotted tangent construction on its 1-D curve. The page takes $T_c^*$ as the cooling temperature at which the axial maximum first reaches the 450 C
# ceiling on the followed branch, with 400 C and 480 C as companion ceilings, and reads Fig. 8
# at the same ceilings.

# %% [markdown]
# ## Parameters and assumptions
#
# The tabulated model inputs are read from the data files below as printed strings.
# Assumptions of the paper kept by the page: steady state, pseudo-homogeneous bed, constant
# $u_s$, $\rho_{mol}$, $c_p$ and pressure, no mass dispersion, no axial heat dispersion,
# heats of reaction at 298 K. The 2-D model has no radial mass dispersion (A4), so each
# radial position converts its own gas.

# %%
def _num(s, scale="1"):
    """A printed string as a float, scaled exactly."""
    return float(Decimal(s) * Decimal(scale))


T1 = load_data("jess-kern-2009-table1.csv", page=PAGE, dtype=str, keep_default_na=False).set_index("item")["printed"]
PJ = load_data("jess-kern-2009-printed.csv", page=PAGE, dtype=str, keep_default_na=False).set_index("item")["printed"]
PP = load_data("post-1989-printed.csv", page=PAGE, dtype=str, keep_default_na=False).set_index("item")["printed"]
T4 = load_data("post-1989-table4.csv", page=PAGE, dtype=str, keep_default_na=False)
F8 = load_data("jess-kern-2009-fig8.csv", page=PAGE, dtype=str, keep_default_na=False)
CV = load_data("check_values.csv", page=PAGE).set_index("name")


def par_from_tables(t1, pj, pp):
    """The model constants from the printed tables (SI)."""
    return dict(
        cf.PAR, u_s=_num(t1.u_s), rho_mol=_num(t1.rho_mol), p=_num(t1.p, "1e5"), L=_num(t1.L),
        d_in=_num(t1.d_R_int, "0.01"), d_ex=_num(t1.d_R_ex, "0.01"), rho_b=_num(t1.rho_b_Fe),
        y_H2=_num(t1.y_H2, "0.01"), lam_rad=_num(t1.lam_rad), c_p=_num(t1.c_p),
        a_int=_num(t1.a_W_int), lam_wall=_num(t1.lam_wall), a_ex=_num(t1.a_W_ex),
        dH=tuple(-_num(pj[k], "1e3") for k in ("dH_FT", "dH_M", "dH_S")),
        k0=tuple(_num(pj[k]) for k in ("k0_FT", "k0_M", "k0_S")),
        E=tuple(_num(pj[k]) for k in ("E_FT", "E_M", "E_S")), K_w=_num(pj.K_w),
        Vp_A=_num(pj.Vp_Aex, "1e-3"), D_mol=_num(pj.D_mol), eps_tau=_num(pj.eps_tau), H_c=_num(pj.H_c), D_post=_num(pp.D))


PAR = par_from_tables(T1, PJ, PP)
_diff = [k for k in PAR if np.any(np.abs(np.subtract(PAR[k], cf.PAR[k])) > 1e-15 * np.abs(cf.PAR[k]))]
assert not _diff, f"model defaults differ from the tables: {_diff}"
T224 = 224.0 + TK
CEIL, CEIL400, CEIL480 = 450.0 + TK, 400.0 + TK, 480.0 + TK
SENS_UNIT = 0.1                          # sensitivities are stated per 10 % change of the input
R_EXTRA_DIGIT = 5e-4                     # R = 8.314 and the same constant with one more digit, 8.3145
SWEEP_T = np.arange(216.0, 236.0)        # the Fig. 8 sweep's cooling temperatures (C)
TAN_T = np.arange(222.0, 242.0)          # the tangent construction's sweep (C), around the low line's contact
TAN_C1 = np.arange(330.0, 411.0, 10.0)   # ceilings (C) around the steep line's contact, 1-D
TAN_C2 = np.arange(360.0, 421.0, 15.0)   # the same, 2-D
RHO_T = (230, 240, 250)                  # temperatures (C) at which the pellet density is inferred
print(f"h_w = {cf.h_wall(PAR):.3f} W/(m2 K), U_overall = {cf.u_overall(PAR):.3f} W/(m2 K), "
      f"Bi_w = {cf.biot_wall(PAR):.4f}, tau_L = {cf.tau_L(PAR):.1f} kg s/m3, "
      f"dT_ad,FT = {cf.dT_ad_ft(PAR):.1f} K")

# %% [markdown]
# ## The data
#
# Five files, all read from the page images (300 ppi) and kept as strings: Table 1 and the
# printed constants and results of Jess and Kern, Post et al.'s Table 4 and printed
# constants, and Fig. 8 of Jess and Kern digitised (two-dimensional curve on the axis, the
# lower trace where the 1-D curve and the 2-D curve at $r$ = 0.35 $d_R$ lie within a line width
# of each other, and the crossings of 400, 450 and 480 C; reading error 0.2 K in
# $T_{cool}$, 1 K in $T_{max}$). A printed number is compared in half-units of its last
# digit; a digitised point is compared within its reading error (rule 35). No other page's
# data are used.

# %%
for f_ in ("jess-kern-2009-table1.csv", "jess-kern-2009-printed.csv", "jess-kern-2009-fig8.csv",
           "post-1989-table4.csv", "post-1989-printed.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))
F8_ERR_TC, F8_ERR_TMAX = 0.2, 1.0          # K, the sidecar's reading errors


def half_units(x, printed):
    """Distance of ``x`` from a printed string in half-units of its last digit."""
    unit = float(Decimal(1).scaleb(Decimal(printed).as_tuple().exponent))
    return (x - float(printed)) / (0.5 * unit)


# %% [markdown]
# ## PyMRM implementation
#
# `model.FTTube` holds both tubes on one assembly. Fields last, `(n_z, n_r, 6)` for 2-D and
# `(n_z, 6)` for 1-D. In z: `construct_convflux_upwind` with unit velocity and fixed inlet
# values (the velocity enters the source), first order, so each cell value sits at its
# downstream face. In r (2-D): `construct_grad` and `construct_div` with `nu = 1` and one
# boundary dictionary per end, symmetry at $r = 0$ and, for $T$ only, the wall in series as a
# Robin condition $\partial T/\partial n + (h_w/\lambda_{rad})T = (h_w/\lambda_{rad})T_{cool}$;
# the concentrations have zero radial diffusivity. The constant operator is assembled once;
# the boundary vector is linear in the inlet and coolant values. The six-field source goes
# through `NumJac` (pointwise, last axis in full), the 1-D wall loss is part of it, and each
# state is one `newton` solve of the whole grid (natural column order: the layout is block
# lower bidiagonal in z). Every solve is checked; a failed solve raises.
#
# The axial maximum is estimated from the local maximum of a cubic fitted to seven values
# around the largest (the axis value is $(9T_1 - T_2)/8$, second order in r). $T_c^*$ is found by continuation along
# $T_{cool}$ from a converged lower state (`D1.1`'s pattern), with steps that shrink as the
# maximum approaches the ceiling and a failed solve never taken as a side. Converged solves
# bracket each crossing, and the code requires `pymrm.checks.find_roots` to return one detected
# root per bracket.
#
# Grids: production $n_z$ = 300, $n_r$ = 10. Each axis has its own ladder, $n_z$ = 150 to
# 1200 at $n_r$ = 10 and $n_r$ = 5 to 40 at $n_z$ = 300, combined as
# $q \approx q_z^{ext} + q_r^{ext} - q(300, 10)$. Other conditions use three grids, (300, 10),
# (150, 10), (300, 5), with the theoretical orders (1 in z, 2 in r) measured on the full
# ladders below. The 1-D numbers come from `model.march_1d` (SciPy Radau
# at rtol 1e-12 at the operating point, LSODA at rtol 1e-10 for the critical roots, with an
# event at $dT/dz = 0$). The 1-D pymrm tube is a second route for selected results, and the 2-D
# model has independent check values.

# %%
NZ, NR = 300, 10
ZL, RL = (150, 300, 600, 1200), (5, 10, 20, 40)
OP_KEYS = ("Tmax_ax", "zmax_ax", "Tmax_r035", "zmax_r035", "XCO", "XH2", "SCH4", "SCO2",
           "T_axis_z1p5", "Twint1", "Twint2")


@dataclass
class Cfg:
    """Everything a break row can change."""
    par: dict = field(default_factory=lambda: PAR)
    heat_basis: str = "per_H2"        # A1
    shift_sign: float = 1.0           # +1: eq 3 as written
    cool_sign: float = 1.0            # M1: +1 is the loss 4U(T_cool - T)/d_R
    local_inlet: bool = False         # A3
    with_wall: bool = True            # eqs 25, 26 in series
    bed_divisor: float = 8.0          # eq 27: d_R/(8 lambda)
    post_scale: bool = True           # R5: eqs 13-15 times a constant factor
    central: bool = True              # R4: central differences
    comp_dT: float = 0.0              # V4 companion solve offset (K)
    v3_U: str = "h_w"                 # V3: the 1-D limit's coefficient
    iso_K_w: float = None             # V1: the closed form's water inhibition
    grid_map: dict = None             # cells actually built for a requested ladder level
    u_eq_key: str = "r3_TC2D_450_C"   # R4: the 2-D limit the 1-D coefficient is matched to
    pj: object = None
    pp: object = None
    t4: object = None
    f8: object = None


C0 = Cfg(pj=PJ, pp=PP, t4=T4, f8=F8)


def kin(cfg, **kw):
    return Kinetics(cfg.par, heat_basis=cfg.heat_basis, shift_sign=cfg.shift_sign, **kw)


def hw(cfg, a_scale=1.0):
    return cf.h_wall(dict(cfg.par, a_int=cfg.par["a_int"] * a_scale), cfg.with_wall)


def U1(cfg):
    return cf.u_overall(cfg.par, cfg.bed_divisor, cfg.with_wall)


def nmap(cfg, axis, n):
    """The cell count actually built for a requested level (a break row can change it)."""
    return (cfg.grid_map or {}).get((axis, n), n)


def tube2(cfg, nz, nr, lam_scale=1.0, a_scale=1.0, k=None, **kw):
    return FTTube(k or kin(cfg), 2, nmap(cfg, "z", nz), nmap(cfg, "r", nr),
                  lam_rad=cfg.par["lam_rad"] * lam_scale, h_w=hw(cfg, a_scale),
                  local_inlet=cfg.local_inlet, **kw)


def tube1(cfg, nz, U=None, k=None, length=None):
    return FTTube(k or kin(cfg), 1, nmap(cfg, "z", nz), U=U1(cfg) if U is None else U,
                  cool_sign=cfg.cool_sign, local_inlet=cfg.local_inlet, length=length)


def march(cfg, tc, U=None, **kw):
    return march_1d(tc, U1(cfg) if U is None else U, cfg.par, kin(cfg), cool_sign=cfg.cool_sign,
                    local_inlet=cfg.local_inlet, **kw)


def tc_march(cfg, ceiling, lo, hi, U=None, n_scan=6):
    return critical_tc_march(U1(cfg) if U is None else U, ceiling, lo, hi, cfg.par, kin(cfg),
                             cool_sign=cfg.cool_sign, local_inlet=cfg.local_inlet, n_scan=n_scan)


def op_point(tb):
    """Operating-point read-outs of a solved 2-D tube (C, m, fractions)."""
    Tax, zax = tube_hot_spot(tb)
    T35, z35 = tube_hot_spot(tb, "r035")
    s, zn = tb.summary(), tb.z_nodes()
    T15 = np.interp(1.5, zn, tb.axis_T())          # a fixed position, not a crossing
    Tw1 = np.interp(1.5, zn, tb.wall_T())
    Tw2 = tb.T_cool + tb.h_w * (Tw1 - tb.T_cool) / cf.u_wall(tb.par)    # eq 26
    return dict(Tmax_ax=Tax - TK, zmax_ax=zax, Tmax_r035=T35 - TK, zmax_r035=z35, XCO=s["XCO"],
                XH2=s["XH2"], SCH4=s["SCH4"], SCO2=s["SCO2"], T_axis_z1p5=T15 - TK,
                Twint1=Tw1 - TK, Twint2=Tw2 - TK)


def run_grids(fn, grids, start):
    """``fn(nz, nr, guess) -> (dict, state)`` on each grid, each started from ``start``."""
    out = {}
    for nz, nr in grids:
        out[(nz, nr)], _ = fn(nz, nr, regrid(start, (nz, nr, 6)))
    return out


def ext_full(res, keys, ratio=2.0):
    """Both-axis extrapolation from the two ladders; orders and error estimates per key."""
    out = {}
    for k in keys:
        oz = observed_orders(lambda n: res[(n, NR)][k], ZL, ratio=ratio)
        orr = observed_orders(lambda n: res[(NZ, n)][k], RL, ratio=ratio)
        q0 = res[(NZ, NR)][k]
        out[k] = dict(ext=oz["extrapolated"] + orr["extrapolated"] - q0,
                      err=oz["error_estimate"] + orr["error_estimate"],
                      oz=oz["orders"], orr=orr["orders"], q0=q0)
    return out


E3_GRIDS = ((NZ, NR), (NZ // 2, NR), (NZ, NR // 2))


def ext3(res, k):
    """Three-grid extrapolation with the orders 1 (z) and 2 (r) of the full ladders."""
    q0, qz, qr = (res[g][k] for g in E3_GRIDS)
    return q0 + (q0 - qz) + (q0 - qr) / 3.0


# %% [markdown]
# ### The study
#
# One function computes every number the page states, for a configuration `Cfg`; the break
# table reruns the parts a defect reaches.

# %%
def part_closed(cfg, M):
    p = cfg.par
    M["c_R"] = p["R"]
    M["c_R_5digit"] = p["R"] + R_EXTRA_DIGIT
    M["c_Uwall"] = cf.u_wall(p)
    M["c_Uoverall"] = U1(cfg)
    M["c_hw"] = hw(cfg)
    M["c_Bi"] = hw(cfg) * 0.5 * p["d_in"] / p["lam_rad"]
    M["c_eta_eq13_over_eq5_240C"] = cf.k_ft(240 + TK, p) / cf.k_hw(240 + TK, p)
    D_post = _num(cfg.pp.D)
    for t in RHO_T:                      # eq 13 over eq 5, eqs 8 and 11: the pellet density they imply
        M[f"c_rho_p_{t}C"] = cf.rho_p_implied(t + TK, p)
        M[f"c_DJK_bed_500K_rho{t}"] = cf.D_app_jk(500.0, p) * p["rho_b"] / M[f"c_rho_p_{t}C"]
    M["c_DJK_bed_over_DPost"] = M["c_DJK_bed_500K_rho240"] / D_post
    M["c_scale_pellet_224"] = float(cf.scale_post(T224, p, post_D_pellet(cfg)))


def post_D_pellet(cfg):
    """Post's D (per volume of bed) per volume of pellet, with the density implied at 240 C (m2/s)."""
    return _num(cfg.pp.D) * cf.rho_p_implied(240 + TK, cfg.par) / cfg.par["rho_b"]


def part_r1m(cfg, M):
    m = march(cfg, T224, ceiling=1000.0 + TK)       # a runaway stops at 1000 C
    for k in ("XCO", "XH2", "SCH4", "SCO2", "zmax"):
        M[f"r1_T1D_{k}"] = m[k]
    M["r1_T1D_Tmax_C"] = m["Tmax"] - TK
    M["_T1D"] = m


def op_fn(cfg, T=T224, lam_scale=1.0, k=None):
    def fn(nz, nr, guess):
        tb = tube2(cfg, nz, nr, lam_scale=lam_scale, k=k)
        tb.solve(T, guess=None)
        return op_point(tb), tb.state
    return fn


def part_r1(cfg, M):
    fn = op_fn(cfg)
    res = {}
    for g in [(n, NR) for n in ZL] + [(NZ, n) for n in RL if n != NR]:
        res[g], _ = fn(*g, None)
    E = ext_full(res, OP_KEYS)
    for k in OP_KEYS:
        M[f"r1_T2D_{k}" + ("_C" if k.startswith("T") else "")] = E[k]["ext"]
    M["_E_op"] = E
    for k in ("Tmax_ax", "XCO"):
        M[f"v4_op_{k}_order_z"] = E[k]["oz"][-1]
        M[f"v4_op_{k}_order_r"] = E[k]["orr"][-1]
    M["r1_T035_minus_T1D_K"] = M["r1_T2D_Tmax_r035_C"] - M.get("r1_T1D_Tmax_C", BASE.get("r1_T1D_Tmax_C"))
    # V4 round-off companion at the finest z level: tighter tol and another ordering
    tb = tube2(cfg, ZL[-1], NR)
    tb.solve(T224)
    a = np.array([op_point(tb)[k] for k in ("Tmax_ax", "XCO")])
    tb2 = tube2(cfg, ZL[-1], NR)
    tb2.solve(T224 + cfg.comp_dT, tol=1e-12, permc_spec="COLAMD", diag_pivot_thresh=1.0)
    b = np.array([op_point(tb2)[k] for k in ("Tmax_ax", "XCO")])
    fin = np.array([abs(res[(ZL[-1], NR)][k] - res[(ZL[-2], NR)][k]) for k in ("Tmax_ax", "XCO")])
    M["v4_companion_over_finest"] = float(np.max(np.abs(a - b) / fin))
    # 1-D finite volumes against the march
    o1 = {}
    for n in ZL:
        t1 = tube1(cfg, n)
        t1.solve(T224)
        o1[n] = (tube_hot_spot(t1)[0] - TK, t1.summary()["XCO"])
    for j, k in enumerate(("Tmax", "XCO")):
        oo = observed_orders(lambda n: o1[n][j], ZL)
        t1d = M.get("_T1D", BASE.get("_T1D"))
        ref = t1d["Tmax"] - TK if k == "Tmax" else t1d["XCO"]
        M[f"v4_1D_{k}_order_z"] = oo["orders"][-1]
        M[f"v4_1D_{k}_gap_over_err"] = abs(oo["extrapolated"] - ref) / oo["error_estimate"]


def tc_fn(cfg, ceilings, lo, lam_scale=1.0, a_scale=1.0, k=None, step=0.5):
    """``fn(nz, nr, guess)`` returning the critical T_cool (C) for each ceiling, from ``lo`` (K)."""
    def fn(nz, nr, guess):
        tb = tube2(cfg, nz, nr, lam_scale=lam_scale, a_scale=a_scale, k=k)
        if guess is None:                       # a cold ramp up to the start
            g = None
            for t in np.arange(T224, lo, 6.0):
                g = tb.solve(t, guess=g)
        r = critical_tc(tb, list(ceilings), lo, lo + 40.0, guess=guess, step=step)
        return {c: v - TK for c, v in r.items()}, tb.lower
    return fn


def tc_ext3(cfg, ceilings, lo, step=0.5, **kw):
    """T_c* (C) by the three-grid extrapolation, the values per grid and the production state.

    The production grid starts at ``lo`` (K); the others 0.4 K below its lowest root, from
    its state.
    """
    r0, st = tc_fn(cfg, ceilings, lo, step=step, **kw)(NZ, NR, None)
    res = {(NZ, NR): r0}
    fn = tc_fn(cfg, ceilings, min(r0.values()) + TK - 0.4, **kw)
    for g in E3_GRIDS[1:]:
        res[g], _ = fn(*g, regrid(st, g + (6,)))
    return {c: ext3(res, c) for c in ceilings}, res, st


def part_r3(cfg, M):
    E, res, st = tc_ext3(cfg, [CEIL400, CEIL, CEIL480], 248.2 + TK)
    M["r3_TC2D_450_C"], M["r3_TC2D_400_C"], M["r3_TC2D_480_C"] = E[CEIL], E[CEIL400], E[CEIL480]
    M["_tc_res"], M["_tc_state"] = res, st


def part_r3lad(cfg, M):
    """Full ladders for T_c*(450) (V4), started from the production state."""
    tres, tst = M.get("_tc_res", BASE.get("_tc_res")), M.get("_tc_state", BASE.get("_tc_state"))
    fn = tc_fn(cfg, [CEIL], tres[(NZ, NR)][CEIL] + TK - 0.4)
    res = {g: {CEIL: v[CEIL]} for g, v in tres.items()}
    for g in [(n, NR) for n in ZL] + [(NZ, n) for n in RL]:
        if g not in res:
            res[g], _ = fn(*g, regrid(tst, (nmap(cfg, "z", g[0]), nmap(cfg, "r", g[1]), 6)))
    M["_tc_lad"] = res
    E = ext_full(res, [CEIL])[CEIL]
    M["v4_TC2D_order_z"], M["v4_TC2D_order_r"] = E["oz"][-1], E["orr"][-1]
    M["v4_TC2D_ext3_minus_full_K"] = abs(M.get("r3_TC2D_450_C", BASE.get("r3_TC2D_450_C")) - E["ext"])
    M["_E_tc"] = E


def part_r3m(cfg, M):
    lo, hi = 235.0 + TK, 275.0 + TK
    M["r3_TC1D_450_C"] = tc_march(cfg, CEIL, lo, hi) - TK
    M["r3_TC1D_400_C"] = tc_march(cfg, CEIL400, lo, hi) - TK
    M["r3_TC1D_480_C"] = tc_march(cfg, CEIL480, lo, hi) - TK


def part_r3u(cfg, M):
    M["r3_U_for_255"] = one_root(lambda U: tc_march(cfg, CEIL, 244.0 + TK, 266.0 + TK, U=U, n_scan=4)
                                 - (255.0 + TK), 340.0, 420.0, n_scan=2, xtol=1e-6)


def part_r3fv(cfg, M):
    """The 1-D finite-volume tube on its z ladder against the march (V4)."""
    lo, hi = 250.0 + TK, 275.0 + TK
    ref = M.get("r3_TC1D_450_C", BASE.get("r3_TC1D_450_C"))
    o = {}
    for n in ZL:
        o[n] = critical_tc(tube1(cfg, n), [CEIL], lo, hi)[CEIL] - TK
    oo = observed_orders(lambda n: o[n], ZL)
    M["v4_TC1D_FV_order_z"] = oo["orders"][-1]
    M["v4_TC1D_FV_gap_over_err"] = abs(oo["extrapolated"] - ref) / oo["error_estimate"]


def part_r3d(cfg, M):
    """Distances between the model, the text and Fig. 8 (needs parts r3 and r3m)."""
    g = lambda k: M[k] if k in M else BASE[k]
    pj, f8 = cfg.pj, cfg.f8
    fx = lambda c, lev: float(f8[(f8.curve == c) & (f8.read_along == "row")
                                 & (f8.T_max_C.astype(float) == lev)].T_cool_C.iloc[0])
    M["r3_gap_K"] = g("r3_TC1D_450_C") - g("r3_TC2D_450_C")
    M["r3_gap_400_K"] = g("r3_TC1D_400_C") - g("r3_TC2D_400_C")
    M["r3_printed_gap_minus_gap_K"] = (_num(pj.TC_1D) - _num(pj.TC_2D)) - M["r3_gap_K"]
    M["r3_fig8_gap_K"] = fx("1D", 450.0) - fx("r0", 450.0)
    M["r3_gap_minus_fig8_gap_K"] = M["r3_gap_K"] - M["r3_fig8_gap_K"]
    M["r3_255_minus_TC1D_K"] = _num(pj.TC_1D) - g("r3_TC1D_450_C")
    M["r3_TC2D_minus_247_K"] = g("r3_TC2D_450_C") - _num(pj.TC_2D)
    M["r3_TC2D_minus_fig8_K"] = g("r3_TC2D_450_C") - fx("r0", 450.0)
    M["r3_TC1D_minus_fig8_K"] = g("r3_TC1D_450_C") - fx("1D", 450.0)
    M["r3_255_minus_fig8_1D_K"] = M["r3_255_minus_TC1D_K"] + M["r3_TC1D_minus_fig8_K"]
    M["r5_base_margin_K"] = g("r3_TC2D_450_C") - (T224 - TK)


def tangent_cross(low, steep):
    """T_cool (C) where a line of slope ``s`` through ``(x0, y0)`` meets the steep line through two points.

    ``low = (x0, y0, s)`` in (T_cool, T_max); ``steep = ((xa, ya), (xb, yb))`` as (T_cool, T_max).
    """
    (x0, y0, s), ((xa, ya), (xb, yb)) = low, steep
    k = (xb - xa) / (yb - ya)                       # dT_cool/dT_max along the steep line
    t_max = (y0 + s * (xa - k * ya - x0)) / (1.0 - s * k)
    return xa + k * (t_max - ya)


def dotted_lines(f8):
    """Fig. 8's two dotted lines from the csv: ``(x0, y0, slope)`` of the low one, two points of the steep one."""
    d = f8[f8.read_along == "dotted"]
    pt = lambda c: d[d.curve == c][["T_cool_C", "T_max_C"]].astype(float).to_numpy()
    (x1, y1), (x2, y2) = pt("tan_low")
    return (x1, y1, (y2 - y1) / (x2 - x1)), (tuple(pt("tan_steep")[0]), tuple(pt("tan_steep")[1]))


def part_r3tf(cfg, M):
    """Fig. 8's own tangent construction: the intersection of its two dotted lines."""
    M["r3_fig8_tangent_1D_C"] = tangent_cross(*dotted_lines(cfg.f8))
    M["r3_255_minus_fig8_tangent_K"] = _num(cfg.pj.TC_1D) - M["r3_fig8_tangent_1D_C"]


def steep_line(caps, tc, slope):
    """Two points of the line of slope ``slope`` (K per K) that touches the steep branch ``tc(caps)`` (C)."""
    cs = CubicSpline(caps, tc)
    dcs = cs.derivative()
    r = find_roots(lambda y: float(dcs(y)) - 1.0 / slope, caps[0], caps[-1], n_scan=8, xtol=1e-9)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"steep contact: {r['message']}")
    y0 = r["roots"][0]
    x0 = float(cs(y0))
    return (x0, y0), (x0 + 1.0, y0 + slope)


def model_tangent(sw_col, caps, tc, slope, steep_slope):
    """The construction of Fig. 8 on a model curve: the line of slope ``slope`` that touches the
    sweep (spline, root of its derivative), met by the line of slope ``steep_slope`` that touches
    the steep branch (T_cool in C)."""
    cs = CubicSpline(TAN_T, sw_col)
    dcs = cs.derivative()
    r = find_roots(lambda x: float(dcs(x)) - slope, TAN_T[1], TAN_T[-2], n_scan=2, xtol=1e-9)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"tangent point: {r['message']}")
    x0 = r["roots"][0]
    return tangent_cross((x0, float(cs(x0)), slope), steep_line(caps, tc, steep_slope))


def part_r3t(cfg, M):
    """The tangent construction of Fig. 8 on the model, with the slopes of the figure's two dotted
    lines: 1-D march, and 2-D axial maximum on the three-grid extrapolation (rule 36: the quantity
    is a difference of crossings of a curve)."""
    (_, _, slope), ((xa, ya), (xb, yb)) = dotted_lines(cfg.f8)
    steep = (yb - ya) / (xb - xa)
    M["_steep_slope"] = steep
    sw1 = np.array([march(cfg, T + TK)["Tmax"] - TK for T in TAN_T])
    c1 = np.array([tc_march(cfg, c + TK, 235.0 + TK, 275.0 + TK) - TK for c in TAN_C1])
    M["r3_TC1D_tangent_C"] = model_tangent(sw1, TAN_C1, c1, slope, steep)
    res = {}
    for g_ in E3_GRIDS:
        tb = tube2(cfg, *g_)
        sw = []
        for T in TAN_T:
            tb.solve(T + TK)
            sw.append(tube_hot_spot(tb)[0] - TK)
        c2, _ = tc_fn(cfg, TAN_C2 + TK, 244.0 + TK)(*g_, None)
        c2 = np.array([c2[c + TK] for c in TAN_C2])
        res[g_] = {"t": model_tangent(np.array(sw), TAN_C2, c2, slope, steep)}
    M["r3_TC2D_tangent_C"] = ext3(res, "t")
    M["_r3_tangent_grid_K"] = abs(M["r3_TC2D_tangent_C"] - res[(NZ, NR)]["t"])
    M["r3_gap_tangent_K"] = M["r3_TC1D_tangent_C"] - M["r3_TC2D_tangent_C"]
    M["r3_TC2D_tangent_minus_247_K"] = M["r3_TC2D_tangent_C"] - _num(cfg.pj.TC_2D)


def part_r3x(cfg, M):
    """CO conversion of the 1-D march just below the 1-D limit (above 1: negative CO behind the hot spot)."""
    tc = (M["r3_TC1D_450_C"] if "r3_TC1D_450_C" in M else BASE["r3_TC1D_450_C"]) - 0.001
    M["r3_XCO_out_below_TC1D"] = march(cfg, tc + TK)["XCO"]


def part_r4(cfg, M):
    base = M.get("r3_TC2D_450_C", BASE.get("r3_TC2D_450_C"))
    b0 = M.get("_tc_res", BASE.get("_tc_res"))[(NZ, NR)][CEIL]
    h = 0.05 if cfg.central else 0.10
    M["r4_sens_unit_pct"] = 100 * SENS_UNIT
    for name, kw in (("lam", "lam_scale"), ("aint", "a_scale")):
        tp = tc_ext3(cfg, [CEIL], b0 + TK + 0.2, **{kw: 1 + h})[0][CEIL]
        if cfg.central:
            tm = tc_ext3(cfg, [CEIL], b0 + TK - 1.8, **{kw: 1 - h})[0][CEIL]
            M[f"r4_S_{name}_K_per_10pct"] = (tp - tm) / (2 * h) * SENS_UNIT
        else:
            M[f"r4_S_{name}_K_per_10pct"] = (tp - base) / h * SENS_UNIT
        M[f"r4_TC2D_{name}_plus_C"] = tp
    M["r4_gap_in_lam_pct"] = 10.0 * (M.get("r3_gap_K", BASE.get("r3_gap_K"))
                                     / M["r4_S_lam_K_per_10pct"])


def part_r4m(cfg, M):
    p = cfg.par
    M["r4_TC1D_caseII_C"] = tc_march(cfg, CEIL, 262.0 + TK, 330.0 + TK, U=hw(cfg), n_scan=8) - TK
    M["r4_TC1D_caseIII_C"] = tc_march(cfg, CEIL, 300.0 + TK, 345.0 + TK, U=cf.u_wall(p)) - TK
    M["r4_TC1D_Ubi_C"] = tc_march(cfg, CEIL, 246.0 + TK, 254.0 + TK, U=cf.u_bi_corrected(p)) - TK
    M["r4_gap_from_lumping_K"] = M.get("r3_TC1D_450_C", BASE.get("r3_TC1D_450_C")) - M["r4_TC1D_Ubi_C"]
    M["r4_TC1D_Ubw_C"] = tc_march(cfg, CEIL, 246.0 + TK, 254.0 + TK, U=cf.u_bi_corrected(p, "wall")) - TK
    M["r4_gap_from_lumping_Ubw_K"] = M.get("r3_TC1D_450_C", BASE.get("r3_TC1D_450_C")) - M["r4_TC1D_Ubw_C"]


def part_r4u(cfg, M):
    tgt = M.get(cfg.u_eq_key, BASE.get(cfg.u_eq_key)) + TK
    M["r4_U1D_equal_2D"] = one_root(lambda U: tc_march(cfg, CEIL, tgt - 15.0, tgt + 30.0, U=U, n_scan=6) - tgt,
                                    300.0, 460.0, n_scan=2, xtol=1e-5)



def part_ratios(cfg, M):
    g = lambda k: M[k] if k in M else BASE[k]
    M["r3_U255_over_Uoverall"] = g("r3_U_for_255") / U1(cfg)
    M["r4_U1D_equal_2D_over_Uoverall"] = g("r4_U1D_equal_2D") / U1(cfg)


def part_r2(cfg, M):
    """Fig. 5 conversions (three-grid extrapolation) and the Fig. 8 sweep (production grid)."""
    for T in (215.0, 235.0, 245.0):
        res = {g: op_fn(cfg, T=T + TK)(*g, None)[0] for g in E3_GRIDS}
        M[f"r2_XCO_{T:.0f}"] = ext3(res, "XCO")
    tb = tube2(cfg, NZ, NR)
    sw = []
    for T in SWEEP_T:
        tb.solve(T + TK)
        sw.append((T, tube_hot_spot(tb)[0] - TK, tube_hot_spot(tb, "r035")[0] - TK,
                   march(cfg, T + TK)["Tmax"] - TK))
    M["_sweep"] = np.array(sw)


def part_fig(cfg, M):
    """Counts against Fig. 5 labels and the digitised Fig. 8 (rule 35)."""
    g = lambda k: M[k] if k in M else BASE[k]
    pj, f8 = cfg.pj, cfg.f8
    hu = [half_units(100 * g(f"r2_XCO_{T}"), pj[f"fig5_{T}"]) for T in ("215", "235", "245")]
    hu.append(half_units(100 * g("r1_T2D_XCO"), pj.fig5_224))
    M["r2_fig5_n_within"] = int(sum(abs(h_) <= 1 for h_ in hu))
    M["r2_fig5_n_within__margin"] = float(min(abs(abs(h_) - 1) for h_ in hu))
    sw = g("_sweep")
    col = f8[f8.read_along == "column"]
    def count(curve, j):
        d = col[col.curve == curve]
        x, y = d.T_cool_C.astype(float).to_numpy(), d.T_max_C.astype(float).to_numpy()
        model = np.array([sw[np.argmin(abs(sw[:, 0] - xi)), j] for xi in x])   # exact nodes
        assert np.all(np.abs(sw[[np.argmin(abs(sw[:, 0] - xi)) for xi in x], 0] - x) < 1e-12)
        dev = np.abs(model - y) / F8_ERR_TMAX
        return int(np.sum(dev <= 1)), float(np.min(np.abs(dev - 1))), len(x), float(np.mean(model - y))
    for name, curve, j in (("r0", "r0", 1), ("pair_r035", "pair", 2), ("pair_1D", "pair", 3)):
        n, mg, tot, bias = count(curve, j)
        M[f"r2_fig8_{name}_n_within"], M[f"r2_fig8_{name}_n_within__margin"] = n, mg
        M[f"r2_fig8_{name}_bias_K"] = bias
        M[f"_n_{name}"] = tot
    rows = f8[f8.read_along == "row"]
    dev = []
    for _, r in rows.iterrows():
        lev = float(r.T_max_C)
        key = {400.0: "400", 450.0: "450", 480.0: "480"}[lev]
        mod = g(f"r3_TC2D_{key}_C") if r.curve == "r0" else g(f"r3_TC1D_{key}_C")
        dev.append((mod - float(r.T_cool_C)) / F8_ERR_TC)
    dev = np.array(dev)
    M["r2_fig8_cross_n_within"] = int(np.sum(np.abs(dev) <= 1))
    M["r2_fig8_cross_n_within__margin"] = float(np.min(np.abs(np.abs(dev) - 1)))
    M["_n_cross"] = len(dev)


def part_printed(cfg, M):
    """R1 against the printed numbers, in half-units of the last digit."""
    g = lambda k: M[k] if k in M else BASE[k]
    pj = cfg.pj
    items = [("Tmax_224", g("r1_T2D_Tmax_ax_C")), ("X_2D_224", 100 * g("r1_T2D_XCO")),
             ("X_1D_224", 100 * g("r1_T1D_XCO")), ("XCO_224", 100 * g("r1_T2D_XCO")),
             ("XH2_224", 100 * g("r1_T2D_XH2")), ("SCH4_224", 100 * g("r1_T2D_SCH4")),
             ("SCO2_224", 100 * g("r1_T2D_SCO2")), ("z_Tmax", g("r1_T2D_zmax_ax"))]
    hu = {k: half_units(v, pj[k]) for k, v in items}
    M["_hu"] = hu
    M["r1_n_within"] = int(sum(abs(v) <= 1 for v in hu.values()))
    M["r1_n_within__margin"] = float(min(abs(abs(v) - 1) for v in hu.values()))
    M["r1_X1D_halfunits"] = hu["X_1D_224"]
    M["r1_printed_XCO_224_pct"] = _num(pj.XCO_224)
    # the paper prints no R: the constant with one more digit (8.3145 at the page's 8.314)
    m5 = march(replace(cfg, par=dict(cfg.par, R=cfg.par["R"] + R_EXTRA_DIGIT)), T224, ceiling=1000.0 + TK)
    M["r1_X1D_halfunits_R83145"] = half_units(100 * m5["XCO"], pj["X_1D_224"])


def part_post(cfg, M):
    """Post et al.: Table 4 recomputed, the refit of D, eq 9 and Table 5."""
    t4, pp = cfg.t4, cfg.pp
    D = _num(pp.D)
    single = t4[t4.merged == ""]
    phi = cf.post_phi(single.dia_mm.astype(float), single.k0_1e4.astype(float), D)
    hu = np.array([half_units(x, s) for x, s in zip(phi, single.phi)])
    M["r5_phi_n_within"] = int(np.sum(np.abs(hu) <= 1))
    M["r5_phi_n_within__margin"] = float(np.min(np.abs(np.abs(hu) - 1)))
    M["_r5_phi_n"] = len(hu)
    num = single[~single.eta.str.startswith("~")]
    eta_th = cf.eta_sphere(cf.post_phi(num.dia_mm.astype(float), num.k0_1e4.astype(float), D))
    hu_e = np.array([half_units(x, s) for x, s in zip(eta_th, num.eta)])
    M["r5_eta_n_within"] = int(np.sum(np.abs(hu_e) <= 1))
    M["r5_eta_n_within__margin"] = float(np.min(np.abs(np.abs(hu_e) - 1)))
    M["_r5_eta_n"] = len(hu_e)
    fit = num[num.eta.astype(float) < 0.95]
    Dfit, se = cf.fit_D(fit.dia_mm.astype(float), fit.k0_1e4.astype(float), fit.eta.astype(float), D)
    M["r5_D_fit"], M["r5_D_fit_se_lnD"], M["_r5_fit_n"] = Dfit, se, len(fit)
    M["r5_D_fit_over_printed"] = Dfit / D
    M["r5_Dm_table5"] = cf.post_dm(_num(pp.T5_T), _num(pp.T5_X), _num(pp.T5_M), _num(pp.T5_mu), _num(pp.T5_Vo))
    M["r5_D_eq9_tau1"] = cf.post_D(_num(pp.tau_low), _num(pp.T5_T), _num(pp.eps), _num(pp.H))
    M["r5_D_eq9_tau2"] = cf.post_D(_num(pp.tau_high), _num(pp.T5_T), _num(pp.eps), _num(pp.H))


def same_x_fn(cfg, k, x_of):
    """T_cool (C) at which the rescaled tube converts as much CO as the base at 224 C."""
    def fn(nz, nr, guess):
        tb = tube2(cfg, nz, nr, k=k)
        g = None
        for t in (T224, 230 + TK, 236 + TK):
            g = tb.solve(t, guess=g)
        target = x_of[(nz, nr)]

        def f(T):
            tb.solve(T, guess=g)
            return tb.summary()["XCO"] - target
        return {"Tx": one_root(f, 218.0 + TK, 240.0 + TK, n_scan=4, xtol=1e-6) - TK}, None
    return fn


def part_r5(cfg, M):
    """The 2-D tube with eqs 13-15 times the constant factor that replaces Jess and Kern's pellet
    diffusivity by Post's, both per volume of pellet: T_c*, equal-conversion T_cool, margin."""
    k = kin(cfg, post=cfg.post_scale, D_post=post_D_pellet(cfg), post_power=0.0)
    xres = {gg: op_fn(cfg)(*gg, None)[0]["XCO"] for gg in E3_GRIDS}
    E, _, _ = tc_ext3(cfg, [CEIL], 247.0 + TK, k=k, step=2.0)
    tx = ext3(run_grids(same_x_fn(cfg, k, xres), E3_GRIDS, np.zeros((NZ, NR, 6))), "Tx")
    M["r5_pellet_TC2D_C"], M["r5_pellet_Tx_C"] = E[CEIL], tx
    M["r5_pellet_margin_K"] = E[CEIL] - tx
    base = M["r5_base_margin_K"] if "r5_base_margin_K" in M else BASE["r5_base_margin_K"]
    M["r5_pellet_margin_shift_K"] = M["r5_pellet_margin_K"] - base
    M["r5_pellet_limit_shift_K"] = E[CEIL] - (M["r3_TC2D_450_C"] if "r3_TC2D_450_C" in M else BASE["r3_TC2D_450_C"])


def part_v(cfg, M):
    p = cfg.par
    # V1: isothermal FT-only tube (pymrm, z ladder) against the closed form E17
    pi = dict(p, k0=(p["k0"][0], 0.0, 0.0))
    xs = {}
    for n in ZL:
        t = FTTube(Kinetics(pi, frozen_T=True), 1, nmap(cfg, "z", n), U=0.0)
        t.solve(T224)
        xs[n] = t.summary()["XCO"]
    oo = observed_orders(lambda n: xs[n], ZL)
    pc = p if cfg.iso_K_w is None else dict(p, K_w=cfg.iso_K_w)
    M["v1_iso_gap_over_err"] = abs(oo["extrapolated"] - cf.xco_isothermal_ft(T224, pc)) / oo["error_estimate"]
    M["v1_iso_order_z"] = oo["orders"][-1]
    # V2: adiabatic invariant E18 in every cell (1-D with U = 0, 2-D with lambda_rad = 0)
    q = cf.heat_per_h2(p, cfg.heat_basis)
    gaps = []
    for tb in (FTTube(kin(cfg), 1, 400, U=0.0, cool_sign=cfg.cool_sign, length=1.0),
               FTTube(kin(cfg), 2, 400, 8, lam_rad=0.0, h_w=hw(cfg), length=1.0)):
        tb.solve(200.0 + TK)
        c = tb.state.reshape(-1, 6)
        cH2in = cf.inlet(p)[0]
        heat = (q[0] * ((cH2in - c[:, 0]) - 3 * c[:, 4] + c[:, 3]) + q[1] * 3 * c[:, 4] + q[2] * c[:, 3])
        gaps.append(np.max(np.abs(c[:, 5] - (200.0 + TK) - heat / (p["rho_mol"] * p["c_p"]))))
    M["v2_invariant_max_K"] = float(max(gaps))
    M["_v2_rise_K"] = float(np.max(c[:, 5]) - (200.0 + TK))
    # V3: lambda_rad -> infinity, 2-D -> 1-D with U = h_w (same n_z)
    U = hw(cfg) if cfg.v3_U == "h_w" else U1(cfg)
    t1 = tube1(cfg, NZ, U=U)
    t1.solve(T224)
    T1 = tube_hot_spot(t1)[0]
    d = []
    for f_ in (10.0, 20.0, 40.0):
        tb = tube2(cfg, NZ, NR, lam_scale=f_)
        tb.solve(T224)
        d.append(tube_hot_spot(tb)[0] - T1)
    M["v3_rate"] = float(np.log2(d[1] / d[2]))
    M["v3_rate_coarse"] = float(np.log2(d[0] / d[1]))
    M["_v3_d"] = d


ALL = ("closed", "r1m", "r1", "r3", "r3m", "r3u", "r3fv", "r3d", "r3lad", "r4", "r4m", "r4u", "r2",
       "fig", "r3tf", "r3t", "r3x", "printed", "post", "r5", "v", "ratios")


def study(cfg, parts=ALL, M=None):
    M = {} if M is None else M
    for name in parts:
        t0 = time.time()
        globals()[f"part_{name}"](cfg, M)
        if cfg is C0:
            TIMES[name] = time.time() - t0
    return M


TIMES, BASE = {}, {}
M = {}
for name in ALL:                 # the base run, part by part, so BASE fills as it goes
    t0 = time.time()
    Mp = study(C0, (name,))
    M.update(Mp)
    BASE.update(Mp)
    TIMES[name] = time.time() - t0
print("seconds per part (here " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# ### Check values
#
# Before any claim, the page's functions are checked against values computed by a second route
# (numpy and scipy, written apart from this page: orthogonal collocation in r with Radau in z
# for the 2-D tube, Radau and LSODA for the 1-D tube, quadrature for the isothermal limit). The
# closed forms, the 1-D rows and Post's arithmetic must agree within each row's tolerance. The
# 2-D rows (`T2D_`, `TC_2D`, `TPP2D`) are properties of the grid-converged model: the page's
# finite-volume values meet them after extrapolation, within ten error estimates (the plan's
# rule V5); each is printed with its ratio and then counted as met.

# %%
def check_values():
    p, Ub = PAR, cf.u_bi_corrected(PAR)
    T1D = BASE["_T1D"]
    eo, et = BASE["_E_op"], BASE["_E_tc"]
    C = dict(
        Uwall_eq26_W_m2K=cf.u_wall(p), Uoverall_eq27_W_m2K=cf.u_overall(p),
        hwall_series_eq25_26_W_m2K=cf.h_wall(p), Bi_wall_hR_over_lam=cf.biot_wall(p),
        U_1D_Bi_corrected_W_m2K=Ub, KHW_eq6_220C=cf.K_hw(220 + TK, p), KHW_eq6_250C=cf.K_hw(250 + TK, p),
        T_kFT_eq13_m3_kg_s=cf.k_ft(T224, p), T_kM_eq14_m3_kg_s=cf.k_m(T224, p),
        T_kS_eq15_m3_kg_s=cf.k_s(T224, p), eta_eq13_over_eq5_240C=BASE["c_eta_eq13_over_eq5_240C"],
        tauL_rhob_L_over_us_kg_s_m3=cf.tau_L(p), dTad_FT_full_H2_K=cf.dT_ad_ft(p),
        TISO_XCO_FTonly_closedform=cf.xco_isothermal_ft(T224, p),
        T1D_XCO=T1D["XCO"], T1D_XH2=T1D["XH2"], T1D_Tmax=T1D["Tmax"] - TK, T1D_zmax=T1D["zmax"],
        T1D_SCH4=T1D["SCH4"], T1D_SCO2=T1D["SCO2"],
        TC_1D_ceil450_C=BASE["r3_TC1D_450_C"], TC_1D_ceil400_C=BASE["r3_TC1D_400_C"],
        TC_1D_Ubicorr_ceil450_C=BASE["r4_TC1D_Ubi_C"], TC_1D_lam_inf_caseII_ceil450_C=BASE["r4_TC1D_caseII_C"],
        U_1D_for_Tc255_W_m2K=BASE["r3_U_for_255"],
        P_phi_6A_496K_Table4=float(cf.post_phi(2.4, 154, PAR["D_post"])),
        P_eta_sphere_6A_496K=float(cf.eta_sphere(cf.post_phi(2.4, 154, PAR["D_post"]))),
        P_Dm_WilkeChang_Table5_m2_s=BASE["r5_Dm_table5"], P_D_eq9_tau1_m2_s=BASE["r5_D_eq9_tau1"],
        P_D_eq9_tau2_m2_s=BASE["r5_D_eq9_tau2"], P_D_JK_gasbasis_500K_m2_s=cf.D_app_jk(500.0, p),
        P_rho_p_implied_230C_kg_m3=BASE["c_rho_p_230C"], P_rho_p_implied_240C_kg_m3=BASE["c_rho_p_240C"],
        P_rho_p_implied_250C_kg_m3=BASE["c_rho_p_250C"], P_D_JK_bedbasis_500K_m2_s=BASE["c_DJK_bed_500K_rho240"],
        TPP_scale_at_T=BASE["c_scale_pellet_224"],
    )
    return C


def grid_rows(Mx):
    """The 2-D rows met under V5: (extrapolated value, error estimate) from the study results Mx.
    A row is built only when its value is in Mx; the error estimates fall back on the base run."""
    g = lambda k: Mx.get(k, BASE.get(k))
    G, eo, et = {}, g("_E_op"), g("_E_tc")
    err_tc = et["err"] + g("v4_TC2D_ext3_minus_full_K")
    if "_E_op" in Mx:
        for k, kk in (("Tmax_ax", "Tmax_ax"), ("zmax_ax", "zmax_ax"), ("Tmax_r035dR", "Tmax_r035"),
                      ("zmax_r035dR", "zmax_r035"), ("XCO", "XCO"), ("XH2", "XH2"), ("SCH4", "SCH4"),
                      ("SCO2", "SCO2"), ("T_axis_z1p5", "T_axis_z1p5"), ("Twint1_z1p5", "Twint1"),
                      ("Twint2_z1p5", "Twint2")):
            G[f"T2D_{k}"] = (eo[kk]["ext"], eo[kk]["err"])
    tr = g("_tc_res")[(NZ, NR)]
    corr_b = abs(g("r3_TC2D_450_C") - tr[CEIL])

    def err3(e3, q0):            # three-grid error, scaled from the base case
        return err_tc * max(abs(e3 - q0) / corr_b, 0.1)
    if "r3_TC2D_450_C" in Mx:
        G["TC_2D_ceil450_C"] = (Mx["r3_TC2D_450_C"], err_tc)
    if "r3_TC2D_400_C" in Mx:
        G["TC_2D_ceil400_C"] = (Mx["r3_TC2D_400_C"], err3(Mx["r3_TC2D_400_C"], tr[CEIL400]))
    for k_, n_, e_ in (("TC_gap_1D_minus_2D_ceil450_K", "r3_gap_K", err_tc), ("T2D_margin_K", "r5_base_margin_K", err_tc),
                       ("TC_2D_lam_x1p05_ceil450_C", "r4_TC2D_lam_plus_C", 2 * err_tc),
                       ("TC_2D_aint_x1p05_ceil450_C", "r4_TC2D_aint_plus_C", 2 * err_tc),
                       ("TPP2D_TC_ceil450_C", "r5_pellet_TC2D_C", 2 * err_tc),
                       ("TPP2D_Tcool_same_XCO_C", "r5_pellet_Tx_C", 2 * err_tc),
                       ("TPP2D_margin_K", "r5_pellet_margin_K", 4 * err_tc)):
        if n_ in Mx:
            G[k_] = (Mx[n_], e_)
    return G


def v5_ratios(Mx):
    """|extrapolated - check value| / error estimate for every 2-D row Mx holds."""
    G = grid_rows(Mx)
    return {k: abs(v - CV.loc[k, "value"]) / e for k, (v, e) in G.items()}, G


CVC = check_values()
V5R, V5G = v5_ratios(BASE)
BASE["v5_max_ratio"] = max(V5R.values())
print("2-D rows, |extrapolated - check value| / error estimate:")
for k, r_ in V5R.items():
    print(f"  {k:32s} {V5G[k][0]:.9g} (error estimate {V5G[k][1]:.1e}): {r_:.2f}")
assert BASE["v5_max_ratio"] <= 10.0, "V5: a 2-D row is further than ten error estimates from its check value"
# The table needs a value for every row; the grid rows get their extrapolated values and are judged by
# V5 above, so only a failure of a row that is not a grid row stops the page.
with contextlib.redirect_stdout(io.StringIO()):
    try:
        assert_check_values({**CVC, **{k: v for k, (v, _) in V5G.items()}}, page=PAGE)
    except AssertionError as e_:
        _bad = [ln for ln in str(e_).splitlines()[1:] if ln.split(":")[0].strip() not in V5G]
        if _bad:
            raise AssertionError("check value(s) fail:\n" + "\n".join(_bad)) from None
DEV = {k: float(v) / float(CV.loc[k, "value"]) - 1.0 for k, v in CVC.items()}
assert len(DEV) + len(V5G) == len(CV) and all(abs(d_) <= float(CV.loc[k, "rtol"]) for k, d_ in DEV.items())
say("Check values: <<n:d>> of <<t:d>> rows agree within their own tolerance (worst relative deviation "
    "<<d:.1e>>); the other <<g:d>> are 2-D grid rows, met when the extrapolated value lies within ten "
    "error estimates of the check value (largest ratio <<w:.2f>>).",
    n=len(DEV), t=len(CV), g=len(V5R), w=BASE["v5_max_ratio"], d=max(abs(v) for v in DEV.values()))

# %% [markdown]
# ## Results
#
# ### R1: the operating point, 224 C (Table 1; text p. 1170; Figs 4, 6, 7)

# %%
H = BASE["_hu"]
say("At $T_{in} = T_{cool}$ = 224 C the 2-D tube peaks on the axis at <<T:.3f>> C at z = <<z:.3f>> m "
    "and converts <<x:.3f>> % of the CO and <<h:.3f>> % of the H2, with carbon selectivities "
    "<<m:.2f>> % to CH4 and <<c:.2f>> % to CO2 (extrapolated in both axes). The 1-D tube (the march) "
    "converts <<x1:.3f>> % and peaks at <<T1:.3f>> C; the 2-D profile at r = 0.35 $d_R$ peaks "
    "<<d35:.2f>> K above it (the paper: the two \"almost exactly\" coincide, p. 1170). Of the "
    "<<n:d>> printed numbers at this point, <<k:d>> lie within half a unit of their last digit; outside: "
    "<<miss>>. The 1-D conversion is <<o:.3f>> half-units beyond the tolerance, with R = <<R:.3f>> J/(mol K) (not printed; "
    "with <<R5:.4f>> the miss is <<h5:+.2f>> half-units, inside), and the local inlet "
    "reading A3 moves it further up (a break row below). The 2-D result is within half a unit of the "
    "printed 31.5 % and outside half a unit of the printed 32 %.",
    T=BASE["r1_T2D_Tmax_ax_C"], z=BASE["r1_T2D_zmax_ax"], x=100 * BASE["r1_T2D_XCO"],
    h=100 * BASE["r1_T2D_XH2"], m=100 * BASE["r1_T2D_SCH4"], c=100 * BASE["r1_T2D_SCO2"],
    x1=100 * BASE["r1_T1D_XCO"], T1=BASE["r1_T1D_Tmax_C"], d35=BASE["r1_T035_minus_T1D_K"],
    n=len(H), k=BASE["r1_n_within"], o=abs(H["X_1D_224"]) - 1, R=BASE["c_R"], R5=BASE["c_R_5digit"],
    h5=BASE["r1_X1D_halfunits_R83145"],
    miss=", ".join(f"{k_} printed {PJ[k_]} ({v_:+.3f} half-units)" for k_, v_ in H.items() if abs(v_) > 1))
say("At Fig. 7's axial position, z = 1.5 m, the model gives <<w1:.2f>> C on the bed side of the wall and "
    "<<w2:.2f>> C at the inner wall surface (eq 26 with the series wall), and <<ax:.2f>> C on the axis.", w1=BASE["r1_T2D_Twint1_C"],
    w2=BASE["r1_T2D_Twint2_C"], ax=BASE["r1_T2D_T_axis_z1p5_C"])
print(f"{'printed':10s} {'value':>9s} {'half-units':>10s}")
for k, v in H.items():
    print(f"{k:10s} {PJ[k]:>9s} {v:10.3f}")

# %% [markdown]
# ### R2: the cooling sweep (Fig. 5 labels, Fig. 8 curves)

# %%
SW = BASE["_sweep"]
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(SW[:, 0], SW[:, 1], "C0-", label=f"2-D, axis (n_z {NZ}, n_r {NR})")
ax.plot(SW[:, 0], SW[:, 2], "C1-", label="2-D, r = 0.35 $d_R$")
ax.plot(SW[:, 0], SW[:, 3], "C2--", label="1-D (march)")
col = F8[F8.read_along == "column"]
for c_, m_, lab in (("r0", "C0o", "Fig. 8, 2-D axis (digitised)"), ("pair", "ks", "Fig. 8, lower trace")):
    d_ = col[col.curve == c_]
    ax.plot(d_.T_cool_C.astype(float), d_.T_max_C.astype(float), m_, mfc="none", ms=5, label=lab)
rw = F8[F8.read_along == "row"]
for c_, m_, key in (("r0", "C0^", "TC2D"), ("1D", "C2^", "TC1D")):
    d_ = rw[rw.curve == c_]
    ax.plot(d_.T_cool_C.astype(float), d_.T_max_C.astype(float), m_, mfc="none")
    ax.plot([BASE[f"r3_{key}_{l}_C"] for l in ("400", "450", "480")], [400, 450, 480], m_[:2] + "x")
ax.axhline(450, color="0.5", lw=0.8)
ax.set_xlabel("$T_{in} = T_{cool}$ (C)")
ax.set_ylabel("maximum axial temperature (C)")
ax.set_xlim(214, 256)
ax.set_ylim(220, 500)
ax.legend(fontsize=7, loc="upper left")
plt.show()
say("Fig. 5 labels: the 2-D tube converts <<a:.2f>>, <<b:.2f>> and <<c:.2f>> % of the CO at 215, 235 "
    "and 245 C (labels 25, 42, 56 %); with 224 C, <<n:d>> of the 4 labels compared lie within half a unit. The fifth label, <<l5>> C "
    "(<<x5>> %), lies above the model's 2-D limit (R3), where the modelled CO concentration is already "
    "negative behind the hot spot (minimum <<cn:.1f>> mol/m3 on the production grid just below the limit), "
    "so the page gives no conversion for it. Fig. 8, "
    "points within the reading error: 2-D axis <<r0:d>> of <<t0:d>> (mean model minus figure "
    "<<b0:+.2f>> K); the lower trace, against the 2-D curve at 0.35 $d_R$ <<p1:d>> of <<t1:d>> "
    "(<<b1:+.2f>> K), against the 1-D curve <<p2:d>> of <<t2:d>> (<<b2:+.2f>> K); the six crossings of "
    "400, 450 and 480 C, <<cr:d>> of <<tc:d>> within 0.2 K. The 2-D sweep curves use the production grid. "
    "At 224 C, the production-grid axial maximum differs from the extrapolated value by <<ge:.2f>> K, "
    "small compared with the 1 K reading error.", a=100 * BASE["r2_XCO_215"], b=100 * BASE["r2_XCO_235"], c=100 * BASE["r2_XCO_245"],
    l5=250, x5=PJ.fig5_250, cn=float(BASE["_tc_state"][..., 1].min()),
    n=BASE["r2_fig5_n_within"], r0=BASE["r2_fig8_r0_n_within"], t0=BASE["_n_r0"],
    b0=BASE["r2_fig8_r0_bias_K"], p1=BASE["r2_fig8_pair_r035_n_within"], t1=BASE["_n_pair_r035"],
    b1=BASE["r2_fig8_pair_r035_bias_K"], p2=BASE["r2_fig8_pair_1D_n_within"], t2=BASE["_n_pair_1D"],
    b2=BASE["r2_fig8_pair_1D_bias_K"], cr=BASE["r2_fig8_cross_n_within"], tc=BASE["_n_cross"],
    ge=abs(BASE["_E_op"]["Tmax_ax"]["q0"] - BASE["r1_T2D_Tmax_ax_C"]))

# %% [markdown]
# ### R3: the runaway limits (p. 1170, p. 1173, Fig. 8)

# %%
say("With the axial maximum at 450 C as the criterion, the 2-D tube is critical at "
    "$T_c^*$ = <<t2:.3f>> C and the 1-D tube at <<t1:.3f>> C: a gap of <<g:.3f>> K, not the printed 8 K "
    "(<<dg:.2f>> K less). At 400 C the gap is <<g4:.3f>> K. Fig. 8 read at the same ceiling gives "
    "<<f2:.2f>> and <<f1:.2f>> C, a gap of <<fg:.2f>> K; model minus figure is <<d2:+.2f>> K (2-D) and "
    "<<d1:+.2f>> K (1-D), against a reading error of 0.2 K, and the gaps differ by <<dgg:+.3f>> K. The "
    "printed 1-D limit, 255 C, is <<d255:.2f>> K above the model's and above the paper's own 1-D curve; "
    "the printed 2-D limit, 247 C, is <<d247:.2f>> K below the model's. Fig. 8 marks $T_{ignition}$ by "
    "two dotted tangents on its 1-D curve that meet at <<fa:.2f>> C, <<fb:.2f>> K below the figure's own "
    "255 C label. It draws no such lines on its 2-D curve. The same construction on the model, with a "
    "steep line of the figure's slope (<<ss:.0f>> K per K) that touches each curve, gives <<ta:.2f>> C (1-D) "
    "and <<tb:.2f>> C (2-D, three-grid extrapolation, <<tg:.2f>> K from the production grid), a gap of "
    "<<tg2:.2f>> K. The printed 247 C lies below the model's 2-D limit on both definitions, by "
    "<<d247:.2f>> K with the 450 C criterion and by <<t247:.2f>> K with the tangents. With the other inputs fixed, a "
    "1-D coefficient $U_{overall}$ = <<U:.2f>> W/(m2 K), <<Ur:.4f>> times eq 27's value, gives a 450 C "
    "crossing at 255 C. "
    "Just below the 1-D 450 C limit the march converts <<xo:.3f>> of the CO, more than all of it: the "
    "modelled CO concentration is negative behind the hot spots near the limits. "
    "The two extrapolations of the 2-D 450 C limit (three grids and the full ladders) differ by "
    "<<e:.1e>> K. The 1-D limit is a march at rtol 1e-10. The Fig. 8 crossing comparison uses a 0.2 K "
    "reading error.", t2=BASE["r3_TC2D_450_C"], t1=BASE["r3_TC1D_450_C"], g=BASE["r3_gap_K"],
    dg=BASE["r3_printed_gap_minus_gap_K"], g4=BASE["r3_gap_400_K"], f2=BASE["r3_TC2D_450_C"] - BASE["r3_TC2D_minus_fig8_K"],
    f1=BASE["r3_TC1D_450_C"] - BASE["r3_TC1D_minus_fig8_K"], fg=BASE["r3_fig8_gap_K"],
    d2=BASE["r3_TC2D_minus_fig8_K"], d1=BASE["r3_TC1D_minus_fig8_K"], dgg=BASE["r3_gap_minus_fig8_gap_K"],
    d255=BASE["r3_255_minus_TC1D_K"], d247=BASE["r3_TC2D_minus_247_K"], U=BASE["r3_U_for_255"],
    Ur=BASE["r3_U255_over_Uoverall"], e=BASE["v4_TC2D_ext3_minus_full_K"],
    fa=BASE["r3_fig8_tangent_1D_C"], fb=BASE["r3_255_minus_fig8_tangent_K"], ta=BASE["r3_TC1D_tangent_C"],
    tb=BASE["r3_TC2D_tangent_C"], tg=BASE["_r3_tangent_grid_K"], tg2=BASE["r3_gap_tangent_K"],
    t247=BASE["r3_TC2D_tangent_minus_247_K"], ss=BASE["_steep_slope"], xo=BASE["r3_XCO_out_below_TC1D"])

# %% [markdown]
# ### R4: what moves the limit (section 7, p. 1173, applied to iron by the page)

# %%
say("Central differences of the 2-D limit, with each parameter varied by $\\pm$5 %, give <<sl:.3f>> K per "
    "10 % of $\\lambda_{rad}$ and <<sa:.3f>> K per 10 % of $\\alpha_{W,int}$ (each $T_c^*$ re-solved and "
    "extrapolated). Divided by this local slope, the 1-D/2-D gap is <<gl:.1f>> % of "
    "$\\lambda_{rad}$, a linear estimate and not a re-solved limit. In the limit "
    "$\\lambda_{rad} \\to \\infty$ the bed is flat and the tube is the 1-D tube with $U = h_w$: "
    "$T_c^*$ = <<c2:.2f>> C (Table 2's case II, here for iron); with $\\alpha_{W,int} \\to \\infty$ as "
    "well, $U = U_{wall}$: <<c3:.2f>> C (case III). The 1-D coefficient that reproduces the 2-D limit is "
    "<<U:.2f>> W/(m2 K), <<Ur:.4f>> of eq 27's value.\n\n"
    "Most of the gap is the lumping in eq 27. With the Biot-corrected coefficient of "
    "`closed_forms.u_bi_corrected` (Biot number $\\alpha_{W,int}R/\\lambda_{rad}$ of the inner wall coefficient alone), "
    "<<Ub:.1f>> W/(m2 K), in place of eq 27's <<Uo:.1f>> W/(m2 K), the 1-D "
    "limit is <<tb:.2f>> C, <<gu:.1f>> K lower, against a gap of <<g:.1f>> K. The 2-D bed loses its heat through "
    "$h_w$, so its own Biot number is $h_wR/\\lambda_{rad}$ = <<bw:.2f>> (printed above), not <<bi:.2f>>; "
    "with it the coefficient is <<Ubw:.1f>> W/(m2 K), the 1-D limit <<tbw:.2f>> C and the "
    "drop <<guw:.1f>> K. The lumping accounts for <<fa:.0f>> to <<fb:.0f>> % of the gap, depending on the "
    "Biot number; no constant is fitted in either variant. A 1-D model with either coefficient is "
    "closer to the 2-D limit of this tube.",
    Ub=cf.u_bi_corrected(PAR), Uo=BASE["c_Uoverall"], tb=BASE["r4_TC1D_Ubi_C"],
    bw=cf.biot_wall(PAR), bi=PAR["a_int"] * 0.5 * PAR["d_in"] / PAR["lam_rad"],
    Ubw=cf.u_bi_corrected(PAR, "wall"), tbw=BASE["r4_TC1D_Ubw_C"], guw=BASE["r4_gap_from_lumping_Ubw_K"],
    fa=100 * BASE["r4_gap_from_lumping_Ubw_K"] / BASE["r3_gap_K"], fb=100 * BASE["r4_gap_from_lumping_K"] / BASE["r3_gap_K"],
    gu=BASE["r4_gap_from_lumping_K"], g=BASE["r3_gap_K"], sl=BASE["r4_S_lam_K_per_10pct"], sa=BASE["r4_S_aint_K_per_10pct"], gl=BASE["r4_gap_in_lam_pct"],
    c2=BASE["r4_TC1D_caseII_C"], c3=BASE["r4_TC1D_caseIII_C"], U=BASE["r4_U1D_equal_2D"],
    Ur=BASE["r4_U1D_equal_2D_over_Uoverall"])

# %% [markdown]
# ### R5: the pellet (Post et al. Table 4, eq 9, Table 5; Jess and Kern eqs 8-12)

# %%
say("**Post's Table 4 recomputed.** $\\phi = R\\sqrt{k^0/D}$ with $D$ = 1.2e-9 m2/s: <<pn:d>> of "
    "<<pt:d>> single rows within half a unit of the printed $\\phi$; the sphere law of eq 8 gives the "
    "printed $\\eta$ within half a unit in <<en:d>> of <<et:d>> rows with a numeric $\\eta$. A least-squares "
    "fit of $\\ln\\eta$ over the <<fn:d>> rows with printed $\\eta$ < 0.95 gives $D$ = <<D:.3e>> m2/s "
    "(approximate relative standard error <<se:.1f>> % for $D$), <<Dr:.3f>> times the printed graphical value. Eq 9 with "
    "Table 5 gives <<d1:.2e>> to <<d2:.2e>> m2/s as tortuosity decreases from 2 to 1.", pn=BASE["r5_phi_n_within"],
    pt=BASE["_r5_phi_n"], en=BASE["r5_eta_n_within"], et=BASE["_r5_eta_n"], fn=BASE["_r5_fit_n"],
    D=BASE["r5_D_fit"], se=100 * BASE["r5_D_fit_se_lnD"], Dr=BASE["r5_D_fit_over_printed"],
    d1=BASE["r5_D_eq9_tau2"], d2=BASE["r5_D_eq9_tau1"])
D_LO, D_HI = _num(PP.D_eq9_low), _num(PP.D_eq9_high)
assert all(D_LO < BASE[f"c_DJK_bed_500K_rho{t}"] < D_HI for t in RHO_T), "outside Post's eq 9 range"
say("**Jess and Kern's pellet against Post's.** Post et al. define the reaction rate and the porosity per "
    "volume of catalyst bed (p. 1113), so their $D$ is on that basis too; Jess and Kern's eq 11 is per volume of pellet. Their apparent "
    "diffusivity, $D_{eff}RT/H$ = <<dp:.2e>> m2/s at 500 K, must be multiplied by $\\rho_b/\\rho_p$ before the two are "
    "compared. No value of $\\rho_p$ was found in the paper, so the page infers one: eq 13 divided by "
    "eq 5 is an effectiveness factor, and eqs 8 and 11 with the printed $V_p/A_{p,ex}$ = 0.5 mm turn it "
    "into <<r2:.0f>> kg/m3 at 240 C (<<r1:.0f>> at 230 C, <<r3:.0f>> at 250 C). Per volume of bed Jess and "
    "Kern's diffusivity is then <<d2:.2e>> m2/s against Post's <<D:.1e>> m2/s, a ratio of <<q:.2f>>; the "
    "densities at 230 and 250 C give <<d1:.2e>> and <<d3:.2e>> m2/s. All three lie inside the range "
    "<<lo:.1e>> to <<hi:.1e>> m2/s that Post et al. estimate from eq 9.", dp=cf.D_app_jk(500.0, PAR),
    r1=BASE["c_rho_p_230C"], r2=BASE["c_rho_p_240C"], r3=BASE["c_rho_p_250C"],
    d1=BASE["c_DJK_bed_500K_rho230"], d2=BASE["c_DJK_bed_500K_rho240"], d3=BASE["c_DJK_bed_500K_rho250"],
    D=PAR["D_post"], q=BASE["c_DJK_bed_over_DPost"], lo=D_LO, hi=D_HI)
one_grid = lambda k=None: tc_fn(C0, [CEIL], 247.0 + TK, k=k, step=2.0)(NZ, NR, None)[0][CEIL]
rho_shift = {t: one_grid(Kinetics(PAR, post=True, D_post=PAR["D_post"] * BASE[f"c_rho_p_{t}C"] / PAR["rho_b"])) - one_grid()
             for t in RHO_T}
say("The remaining difference moves the runaway limit and the operating temperature together. With strong pore diffusion "
    "the effective constants scale with $\\sqrt{D}$, so Post's value, with the density at 240 C, multiplies eqs 13-15 by "
    "<<s:.3f>> (a constant, taken at 224 C; Post's eq 9 and Jess and Kern's eq 11 contain the same factor $RT$). The 2-D "
    "limit at the 450 C ceiling is then <<tc:.2f>> C, <<dl:.1f>> K higher, and the base conversion is reached at "
    "<<tx:.2f>> C instead of 224 C. The margin, the limit minus the cooling temperature that gives the base conversion, "
    "is <<mp:.2f>> K against <<mb:.2f>> K, a shift of <<dm:.1f>> K. With this density the choice between the two "
    "diffusivities moves the runaway limit (<<dl:.1f>> K) by about as much as the choice between a 1-D and a 2-D model (<<g:.1f>> K). "
    "The size depends on the inferred density: on the (<<nz:d>>, <<nr:d>>) grid the limit moves by <<s1:.1f>> K with the density at 230 C, "
    "<<s2:.1f>> K with that at 240 C and <<s3:.1f>> K with that at 250 C. "
    "This is a sensitivity: Post et al. inferred $D$ from runs on cobalt catalysts, Jess and Kern's pellet is iron.",
    s=BASE["c_scale_pellet_224"], tx=BASE["r5_pellet_Tx_C"], tc=BASE["r5_pellet_TC2D_C"],
    dl=BASE["r5_pellet_limit_shift_K"], g=BASE["r3_gap_K"], mp=BASE["r5_pellet_margin_K"], mb=BASE["r5_base_margin_K"],
    dm=BASE["r5_pellet_margin_shift_K"], nz=NZ, nr=NR, s1=rho_shift[230], s2=rho_shift[240], s3=rho_shift[250])

# %% [markdown]
# ## Validation
#
# These checks use identities, grid comparisons and independently computed reference values.

# %%
e_op, e_tc = BASE["_E_op"], BASE["_E_tc"]
say("**V1 isothermal limit.** The pymrm tube with only FT and no heat release converges at observed "
    "order <<o:.3f>> (theory 1) to the closed form E17; extrapolated, it lies <<g:.2f>> error estimates "
    "from it.", o=BASE["v1_iso_order_z"], g=BASE["v1_iso_gap_over_err"])
say("**V2 adiabatic invariant** (E18, an identity of the scheme): with $\\lambda_{rad} = U = 0$, "
    "$T_{in}$ = 200 C and L = 1 m, temperature minus the heat released over $\\rho_{mol}c_p$ is constant to "
    "<<g:.1e>> K in every cell, over a rise of <<r:.1f>> K.", g=max(BASE["v2_invariant_max_K"], 1e-16),
    r=BASE["_v2_rise_K"])
say("**V3 $\\lambda_{rad} \\to \\infty$.** At 224 C the 2-D maximum minus the 1-D maximum with $U = h_w$ "
    "falls as $\\lambda_{rad}^{-p}$ with p = <<a:.3f>> (10 to 20 times $\\lambda_{rad}$) and <<b:.3f>> (20 "
    "to 40 times).", a=BASE["v3_rate_coarse"], b=BASE["v3_rate"])
say("**V4 grids.** Observed orders on the three finest levels: 2-D maximum at 224 C <<a:.3f>> in z and "
    "<<b:.3f>> in r, CO conversion <<c:.3f>> and <<d:.3f>>, $T_c^*$ <<e:.3f>> and <<f:.3f>> (theory 1 and "
    "2). The three-grid extrapolation of $T_c^*$ differs from the full ladders by <<g:.1e>> K; the "
    "production grid (300, 10) alone lies <<pg:.1f>> K above it. The 1-D "
    "finite-volume tube converges at order <<h:.3f>> to the march (<<i:.2f>> error estimates away at "
    "224 C, <<j:.2f>> for $T_c^*$). A second solve on the finest z level uses Newton tolerance 1e-12 and "
    "another column ordering. The larger of the changes in the maximum and conversion, each relative to "
    "its finest-grid difference, is <<k:.1e>>.",
    a=BASE["v4_op_Tmax_ax_order_z"], b=BASE["v4_op_Tmax_ax_order_r"], c=BASE["v4_op_XCO_order_z"],
    d=BASE["v4_op_XCO_order_r"], e=BASE["v4_TC2D_order_z"], f=BASE["v4_TC2D_order_r"],
    g=BASE["v4_TC2D_ext3_minus_full_K"], pg=BASE["_tc_res"][(NZ, NR)][CEIL] - BASE["r3_TC2D_450_C"], h=BASE["v4_1D_Tmax_order_z"], i=BASE["v4_1D_Tmax_gap_over_err"],
    j=BASE["v4_TC1D_FV_gap_over_err"], k=max(BASE["v4_companion_over_finest"], 1e-16))
print("z ladder orders (T_max, X_CO, T_c*):", [np.round(e_op[k]["oz"], 3) for k in ("Tmax_ax", "XCO")],
      np.round(e_tc["oz"], 3))
print("r ladder orders (T_max, X_CO, T_c*):", [np.round(e_op[k]["orr"], 3) for k in ("Tmax_ax", "XCO")],
      np.round(e_tc["orr"], 3))
say("**Check values.** <<n:d>> non-grid rows meet their own tolerances. The check-value cell also "
    "reports the separate V5 results for the extrapolated grid rows.", n=len(DEV))

# %% [markdown]
# ### The claims

# %%
COUNT_MARGIN = 1e-3
FIG8_DIFF_ERR = 0.28        # K, reading error of a difference of two crossings (0.2 K each, in quadrature)
STRUCTURAL = {
    "r4_sens_unit_pct": "the unit of the sensitivities is a convention (K per 10 %), not a result",
    "v2_invariant_max_K": "E18: temperature and the heat released move together under the same operator",
}
BOUNDS = {
    "v1_iso_gap_over_err": (None, 1.0, "chosen", "extrapolated value within one error estimate of the second route"),
    "v1_iso_order_z": (0.9, 1.1, "theory", "first-order upwind"),
    "v2_invariant_max_K": (None, 1e-8, "identity", STRUCTURAL["v2_invariant_max_K"]),
    "v3_rate": (0.8, 1.2, "theory", "2-D -> 1-D with U = h_w at rate 1/lambda_rad"),
    "v3_rate_coarse": (0.7, 1.3, "theory", "2-D -> 1-D with U = h_w at rate 1/lambda_rad"),
    "r3_gap_minus_fig8_gap_K": (-FIG8_DIFF_ERR, FIG8_DIFF_ERR, "chosen",
                                "model gap minus Fig. 8 gap within the reading error of a difference of two crossings"),
    "v5_max_ratio": (None, 1.0, "chosen", "2-D rows: extrapolated value within one error estimate of the second route"),
    "v4_companion_over_finest": (None, 1e-2, "chosen", "plan: round-off 100 times below the finest difference"),
    "v4_TC2D_ext3_minus_full_K": (None, 5e-3, "chosen", "plan error budget: about 1e-3 K after extrapolation"),
    "v4_1D_Tmax_gap_over_err": (None, 1.0, "chosen", "extrapolated value within one error estimate of the second route"),
    "v4_1D_XCO_gap_over_err": (None, 1.0, "chosen", "extrapolated value within one error estimate of the second route"),
    "v4_TC1D_FV_gap_over_err": (None, 1.0, "chosen", "extrapolated value within one error estimate of the second route"),
}
for k in ("v4_op_Tmax_ax_order_z", "v4_op_XCO_order_z", "v4_TC2D_order_z", "v4_1D_Tmax_order_z",
          "v4_1D_XCO_order_z", "v4_TC1D_FV_order_z"):
    BOUNDS[k] = (0.9, 1.1, "theory", "first-order upwind in z (plan stop rule)")
for k in ("v4_op_Tmax_ax_order_r", "v4_op_XCO_order_r", "v4_TC2D_order_r"):
    BOUNDS[k] = (1.8, 2.2, "theory", "second-order finite volumes in r (plan stop rule)")
LOOSE = {"r3_TC1D_tangent_C": 1e-6, "r2_fig8_r0_bias_K": 0.02, "r2_fig8_pair_r035_bias_K": 0.05, "r2_fig8_pair_1D_bias_K": 0.05,
         "r5_pellet_margin_shift_K": 1e-3, "r1_T2D_zmax_ax": 1e-3, "r1_T2D_zmax_r035": 1e-3, "r1_T1D_zmax": 1e-6}
RTOL = 1e-4                 # extrapolated grid values; the closed forms and march values are tighter
TIGHT = ("c_", "r1_T1D", "r3_TC1D", "r3_U", "r4_TC1D", "r4_U1D", "r5_D", "r5_phi", "r5_eta")


def register(M):
    for name, v in M.items():
        if name.startswith("_") or name.endswith("__margin"):
            continue
        if name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, structural=name in STRUCTURAL, note=note)
        elif name + "__margin" in M:
            claims.exact(name, v, margin=M[name + "__margin"], min_margin=COUNT_MARGIN)
        else:
            rt = LOOSE.get(name, 1e-7 if name.startswith(TIGHT) else RTOL)
            claims.value(name, v, rtol=rt, note=("structural: " + STRUCTURAL[name]) if name in STRUCTURAL else None)
            if name in STRUCTURAL:
                claims.metrics[name]["structural"] = True


register(BASE)
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# Every non-structural number registered above has a row that moves it. Each row injects one
# defect through `Cfg` (a reading of the paper, a printed entry, a method or grid setting) and
# reruns the parts of the study the defect reaches; the claims it fails are counted. Only
# finite values are recorded. A part that raises, for example when the critical-temperature
# search with eq 28's printed sign fails to find a bracketed root, is reported separately.

# %%
def shift_printed(cfg):
    """Every printed number one unit up in its last digit (a misread table)."""
    def up(s_):
        try:
            d = Decimal(s_.lstrip("~"))
        except Exception:
            return s_
        return ("~" if s_.startswith("~") else "") + str(d + Decimal(1).scaleb(d.as_tuple().exponent))
    t4 = cfg.t4.copy()
    for c_ in ("phi", "eta"):
        t4[c_] = [up(v) for v in t4[c_]]
    pj, pp = cfg.pj.map(up), cfg.pp.map(up)
    return replace(cfg, pj=pj, pp=pp, t4=t4, par=par_from_tables(T1, pj, pp))


def shift_fig8(cfg):
    """Fig. 8's 2-D crossings read 0.3 K to the right, every column point 1 K up (a calibration slip)."""
    f8 = cfg.f8.copy()
    f8["T_cool_C"] = [f"{float(v) + 0.3:.2f}" if (c == "r0" and r == "row") else v
                      for v, c, r in zip(f8.T_cool_C, f8.curve, f8.read_along)]
    f8["T_max_C"] = [f"{float(v) + 1.0:.2f}" if r == "column" else v for v, r in zip(f8.T_max_C, f8.read_along)]
    return replace(cfg, f8=f8)


def shift_dotted(cfg):
    """Fig. 8's steep dotted line read 1 K to the right in T_cool."""
    f8 = cfg.f8.copy()
    f8["T_cool_C"] = [f"{float(v) + 1.0:.3f}" if c == "tan_steep" else v for v, c in zip(f8.T_cool_C, f8.curve)]
    return replace(cfg, f8=f8)


P_FULLWALL = dict(PAR, wall_frac=1.0)
DEFECTS = [  # (row, configuration, parts rerun)
    ("heats per mol of reaction (A1 literal)", replace(C0, heat_basis="per_reaction"), ("r1m",)),
    ("eq 28 cooling sign as printed (M1)", replace(C0, cool_sign=-1.0), ("r1m", "r3m")),
    ("inlet concentration p/(R T_in) (A3 alternative)", replace(C0, local_inlet=True), ("r1m", "r1", "printed", "r3u")),
    ("U_wall dropped from the series", replace(C0, with_wall=False),
     ("closed", "r1", "r3", "r3m", "r3d", "r4m", "r4u", "ratios")),
    ("d_R/(4 lambda) in eq 27", replace(C0, bed_divisor=4.0), ("closed", "r3m", "r3d", "ratios")),
    ("shift run backwards", replace(C0, shift_sign=-1.0), ("r1m", "r1", "printed")),
    ("wall thickness d_ex - d_in (A7 alternative)", replace(C0, par=P_FULLWALL), ("closed", "r4m")),
    ("pellet factor 1 in R5", replace(C0, post_scale=False), ("r5",)),
    ("forward differences over 10 % in R4", replace(C0, central=False), ("r4",)),
    ("every printed number one unit up in its last digit", shift_printed(C0), ("closed", "printed", "fig", "r3d", "post")),
    ("Fig. 8 read 0.3 K right and 1 K up", shift_fig8(C0), ("fig", "r3d")),
    ("finest ladder levels built with 900 (z) and 30 (r) cells", replace(C0, grid_map={("z", 1200): 900, ("r", 40): 30}),
     ("r1m", "r1", "r3lad", "r3m", "r3fv", "v")),
    ("companion solve at T_cool 1e-3 K high", replace(C0, comp_dT=1e-3), ("r1",)),
    ("V3 limit with U_overall instead of h_w", replace(C0, v3_U="U_overall"), ("v",)),
    ("closed form E17 without water inhibition", replace(C0, iso_K_w=0.0), ("v",)),
    ("1-D coefficient matched to the 2-D limit at 400 C", replace(C0, u_eq_key="r3_TC2D_400_C"), ("r4u", "ratios")),
    ("lambda_rad 15 % high", replace(C0, par=dict(PAR, lam_rad=1.15 * PAR["lam_rad"])), ("r3", "r3d", "r2", "fig", "r3t")),
    ("steep dotted line of Fig. 8 shifted 1 K in T_cool", shift_dotted(C0), ("r3tf",)),
    ("R = 8.31 (not printed)", replace(C0, par=dict(PAR, R=8.31)), ("closed", "r1m", "printed")),
    ("methanation and shift off", replace(C0, par=dict(PAR, k0=(PAR["k0"][0], 0.0, 0.0))), ("r3x",)),
]
CONTROLS = [("control: clean rerun of the cheap parts", C0, ("closed", "r1m", "printed", "post"))]
claims.define_rows([r_ for r_, _, _ in CONTROLS + DEFECTS])
BREAK, CRASH, _tb = [], set(), time.time()
for row, c_, parts in CONTROLS + DEFECTS:
    Mb = {}
    for p_ in parts:
        try:
            with np.errstate(all="ignore"):
                study(c_, (p_,), M=Mb)
        except (ValueError, RuntimeError, np.linalg.LinAlgError, IndexError, KeyError, ZeroDivisionError) as e:
            print(f"{row} [{p_}]: {type(e).__name__}: {str(e)[:90]}")
            CRASH.add(row)
    _r5 = [r_ for r_ in v5_ratios(Mb)[0].values() if np.isfinite(r_)]   # the check-row comparison under this row
    if _r5:
        Mb["v5_max_ratio"] = max(_r5)
    for name in claims.metrics:
        if claims.metrics[name].get("structural"):
            continue
        x_ = Mb.get(name, None)
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue                      # only finite values (rule 11)
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    if not any(r_ == row for r_, _, _ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))
TIMES["break table"] = time.time() - _tb

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
_bad = [(r_, m_) for r_, m_, c_ in BREAK if r_.startswith("control") and c_]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<52} {'claims failed':>13}")
for r_, _, _ in CONTROLS + DEFECTS:
    print(f"{r_[:52]:<52} {sum(by_row.get(r_, [])):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
print(f"rows with a part that raised: {', '.join(sorted(CRASH)) or 'none'}")
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")
print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCTURAL[k_]}")
print(f"\nrun time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# ## What the numbers say
#
# The finding, each number set against its own error.

# %%
say("The stated model reproduces Jess and Kern's operating point (<<k:d>> of <<n:d>> printed numbers "
    "within half a unit) but not their printed limits. On one definition (450 C on the axis) the 2-D limit "
    "is <<t2:.3f>> C (its two extrapolations agree to <<e:.0e>> K) and the 1-D limit is <<t1:.3f>> C. The "
    "gap is <<g:.2f>> K and agrees with Fig. 8 at the same ceiling (<<fg:.2f>> K), with a difference of "
    "<<dgg:+.3f>> K inside the <<re:.2f>> K reading error of a difference. The paper prints an 8 K gap. Both model limits sit "
    "<<s2:.2f>> and <<s1:.2f>> K above the figure's crossings, more than its reading error, while the gap "
    "agrees within the reading error of the difference. The printed 255 C, in the text and on Fig. 8's label, lies "
    "<<d255:.2f>> K right of Fig. 8's own 1-D curve; the model needs a 1-D coefficient "
    "<<pc:.1f>> % above eq 27 to reach it. At the local sensitivities, the gap equals a "
    "<<gl:.0f>> % change of $\\lambda_{rad}$ (<<sl:.2f>> K per 10 %) or a similar change of "
    "$\\alpha_{W,int}$ (<<sa:.2f>> K per 10 %), a linear estimate. On one basis the pellet diffusivities of "
    "the two papers agree within the range Post et al. estimate.",
    k=BASE["r1_n_within"], n=len(H), t2=BASE["r3_TC2D_450_C"], t1=BASE["r3_TC1D_450_C"],
    g=BASE["r3_gap_K"], fg=BASE["r3_fig8_gap_K"], e=BASE["v4_TC2D_ext3_minus_full_K"],
    dgg=BASE["r3_gap_minus_fig8_gap_K"], s2=BASE["r3_TC2D_minus_fig8_K"], s1=BASE["r3_TC1D_minus_fig8_K"], d255=BASE["r3_255_minus_fig8_1D_K"], re=FIG8_DIFF_ERR,
    pc=100 * (BASE["r3_U255_over_Uoverall"] - 1), gl=BASE["r4_gap_in_lam_pct"], sl=BASE["r4_S_lam_K_per_10pct"],
    sa=BASE["r4_S_aint_K_per_10pct"])

# %% [markdown]
# What the page does not claim: that 255 C is a typo or what Jess and Kern computed (the printed 255 C,
# in the text and on Fig. 8's label, lies right of Fig. 8's own 1-D curve, and the page reports both against the model); that the hot spots at the
# limit are physical (the iron catalyst starts to deactivate by sintering at about 260 C, and
# the page applies eqs 13-15 at bed temperatures above the paper's allowed maximum, and the modelled CO concentration is negative behind the hot spots near the limits, as the R3 numbers show); any comparison
# with a plant; that Post's diffusivity, inferred from experiments with Zr-promoted cobalt on silica, applies to
# Jess and Kern's iron pellet (R5 compares two values and runs one sensitivity); anything for cobalt; C5+ selectivity,
# pressure drop or gas contraction (constant $u_s$ and $\rho_{mol}$).

# %% [markdown]
# ## What pymrm adds
#
# pymrm computes the 2-D tube, the continuation along the cooling temperature and the critical
# roots; the 1-D numbers come from a scipy march (Radau at the operating point, LSODA for the
# critical roots), and the 1-D pymrm finite-volume tube on the same assembly is their second
# route. The 2-D tube is one steady grid of $(n_z, n_r, 6)$ unknowns:
# `construct_convflux_upwind` in z, `construct_grad` and `construct_div` with `nu = 1` in r
# with the wall in series as one Robin dictionary, zero radial diffusivity for the five
# concentrations, the source through `NumJac`, and `newton` for the whole grid, started from
# the converged state at the last cooling temperature. `pymrm.checks.find_roots` is used
# for bracketed scalar searches, including the critical temperatures.
# `pymrm.checks.observed_orders` gives the orders and extrapolations. The claimed 2-D values
# are pymrm, the claimed 1-D values are scipy, and the check values come from collocation in r
# with Radau in z. The closed forms and Post's arithmetic are numpy. Beyond the paper, the page
# adds one definition for both limits, the comparison with Fig. 8, the sensitivities and limit
# cases of section 7 applied to iron, and a comparison with the pellet diffusivity of Post et al.

# %% [markdown]
# ## Reuse
#
# - `model.FTTube(Kinetics(par), dim=2, n_z, n_r)` is a steady wall-cooled tube with radial
#   conduction and a wall in series; for another reaction system replace `Kinetics.source`
#   (fields last, pointwise, the change per metre of tube) and `FTTube.inlet_values`, which sets
#   a feed of H₂ and CO. The layout is five concentrations and the temperature: leave the
#   concentrations that you do not need at zero. `summary` is for H₂ and CO only. So are
#   `march_1d` and `critical_tc_march`, which set that feed themselves. `dim=1` with
#   `U` gives the lumped tube on the same assembly.
# - `model.critical_tc(tube, ceilings, lo, hi)` (all temperatures in K) follows the start-up
#   branch and returns the cooling temperature at which the axial maximum reaches each ceiling.
#   It is a runaway limit only where the maximum rises steeply there: compare two ceilings. For
#   another tube diameter change `d_in` and `d_ex` together (the wall is half their difference),
#   and refine the grid (V4 gives the offset of the (300, 10) grid on Table 1's tube).
# - `closed_forms.h_wall`, `u_overall` and `u_bi_corrected` give the wall coefficients. For a
#   1-D model of a tube like this one `u_bi_corrected` comes closer to the 2-D limit than eq 27
#   (R4). Froment, De Wilde and Bischoff (Chemical Reactor Analysis and Design, 3rd ed., p. 578)
#   give the bed term of eq 27 and name Crider and Foss (1965) among those with "slightly different
#   but analogous relationships"; the page did not trace the formula to its first source.
# - `scale_post(T, par, D)` rescales effective rate constants to another pellet diffusivity in the
#   strong-diffusion limit; `D` is required, per volume of pellet and at the temperature `T` (Post
#   et al.'s value is per volume of bed: divide it by the solid fraction $\rho_b/\rho_p$). For a tube
#   use `Kinetics(par, post=True, D_post=D)` with `D` at 224 °C: it keeps the factor at its value
#   there, as R5 does (another temperature: `T_ref`).
#   With `post_power=1` the diffusivity `D` stays constant while Jess and Kern's grows with $T$; the
#   factor then falls along the hot spot, and the limit comes out higher than with the default.
# - Related pages: `D1.1` (Froment's fixed-bed ladder), `D2.2`, `D2.3` (runaway criteria),
#   `D3.5` (ethylene oxide multitubular), `C2.7` (Fischer-Tropsch rate laws), `F2.3`.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

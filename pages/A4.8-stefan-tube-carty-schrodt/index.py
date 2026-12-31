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
# title: "Stefan tube: what the Carty and Schrodt profiles decide"
# description: "Taylor and Krishna's (1993) account of one experiment of Carty and Schrodt (1975) in a ternary Stefan tube. Under the page's rule, the plotted points distinguish Maxwell-Stefan from linear and separate binary Stefan profiles. The vapour-vapour interaction remains undecided."
# categories: [sec:A, struct:S9, tier:T0, data:tier4, phase:gas]
# date: 2026-12-01
# ---
#
# # Stefan tube: what the Carty and Schrodt profiles decide
#
# **Catalog ID:** `A4.8` · **Structures:** `S9` (implicit multicomponent flux) · **Tier:** T0
#
# Acetone and methanol evaporate from a liquid pool at the bottom of a tube and diffuse up
# through stagnant air; a stream of gas across the top keeps the mole fraction of the vapours there at
# essentially nothing. Taylor and Krishna (1993) present one of the experiments of Carty and Schrodt (1975) as
# "An Experimental Test of the Maxwell-Stefan Equations". This page asks what the 20 composition points
# of the book's re-plot of that experiment can and cannot tell apart: the Maxwell-Stefan model, the same model
# without the acetone-methanol friction, and cheaper routes built on effective diffusivities.
# **By the page's rule the points reject the linear profiles and the separate binary Stefan profiles (rms 0.1093 and 0.0705 in mole
# fraction, against 0.0171 for Maxwell-Stefan with nothing fitted), but not the friction-free route, the book's
# effective-diffusivity route (Example 8.6.1) or Wilke diffusivities: at the points these differ from Maxwell-Stefan by
# rms 0.0103 or less, and the rule asks for an rms gap of at least 0.0160.** A separate test, the slope of the
# acetone/methanol ratio along the tube, leaves the acetone-methanol friction undecided: that verdict rests on one
# station and on the weights.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.31.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A4.8-stefan-tube-carty-schrodt"  # equals the page directory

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
# Imports. pymrm contributes the finite-volume model (construct_grad, construct_div, NumJac, newton)
# and the order study (observed_orders); every headline number comes from the closed forms in
# closed_form.py (numpy and scipy) and from the digitised points.
import re
import time
from dataclasses import dataclass, field, replace
from decimal import Decimal

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
from model import StefanTube, ladder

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
# In a Stefan tube the liquid mixture evaporates at the bottom, the vapours diffuse to the top and
# are swept away; the carrier gas (air) does not dissolve, so its net flux is zero and the
# diffusion flux of air down the tube is balanced by a convective flux up the tube. For one vapour
# this is Stefan diffusion. For two vapours in one carrier the Maxwell-Stefan equations couple the
# three species. In the model used here, diffusion-induced convection makes the air profile nonlinear,
# and including acetone-methanol friction changes the vapour ratio along the tube.
#
# **Source decision.** The experiment is R. Carty and J. T. Schrodt, *Ind. Eng. Chem. Fundam.* 14,
# 276-278 (1975). That paper is not on disk and was not read. The page is built from the account in
# R. Taylor and R. Krishna, *Multicomponent Mass Transfer*, Wiley 1993, drawing on Example 2.1.1 ("Multicomponent
# Diffusion in a Stefan Tube: An Experimental Test of the Maxwell-Stefan Equations", pp. 21-23),
# Section 8.3 (the exact matrix solution) and Section 8.6 with Example 8.6.1 (the effective-diffusivity
# route), all read from page images. **The data points are the book's re-plot of the experiment
# (its Figure 2.5, the same points in Figure 8.11), read from a 600 ppi scan: they are not Carty and
# Schrodt's published measurements**, and what the page says about "the data" is a statement about
# that figure. The print captions Figure 2.5 as "Figure 2.4", the number of the schematic on p. 21;
# the page cites it as Figure 2.5 (p. 23, as the text on p. 22 calls it).
#
# **"Arnold diffusion".** The catalogue title carries it; in the book the Arnold works cited are an
# unsteady evaporation model (Arnold 1944) and the Loschmidt tube (Arnold 1965, Arnold and Toor
# 1967), none a steady Stefan tube, so the page stays on Carty and Schrodt and does not open Arnold's
# experiments.
#
# **One experiment.** The book gives the points of one of their experiments (p. 21); the verdicts below are
# about that one. It concludes that the agreement supports the Maxwell-Stefan formulation, and cites Bres and
# Hatzfeld (1977) and Hesse and Hugo (1972) for the same conclusion (p. 22); none of these papers was read.
#
# **The question.** Example 2.1.1 finds the agreement between the Maxwell-Stefan profiles and the
# points "quite good" (p. 22); Example 8.6.1 finds its effective-diffusivity profiles "in rather good
# agreement" with the exact ones and with the experimental data of Carty and Schrodt, and its fluxes "in
# excellent agreement" with the exact ones (p. 207). Does the model reproduce the points, and can the points tell
# it from the cheaper routes? A4.9 is the page where the multicomponent interaction is decisive; here the
# points leave it undecided.

# %% [markdown]
# ## The published model
#
# Species 1 acetone, 2 methanol, 3 air (carrier, insoluble, $N_3 = 0$); constant $T$ and $P$, ideal
# gas, so $c_t$ and the pair diffusivities $D_{ij}$ are constant and the fluxes $N_i$ are uniform along
# the tube. All equation numbers are the book's.
#
# - **Maxwell-Stefan ODEs** (Eq 2.1.16, Example 2.1.1):
#   $\dfrac{dx_i}{dz} = \sum_{j=1}^{3} \dfrac{x_i N_j - x_j N_i}{c_t D_{ij}}$, $i = 1, 2$, with
#   $x_i(0)$ at the liquid surface and $x_i(l)$ at the top. The book integrates them by Runge-Kutta
#   with a two-dimensional Newton search on $(N_1, N_2)$.
# - **Flux law** (Eqs 2.1.20-2.1.25): $(J) = -c_t [B]^{-1} (\nabla x)$ with
#   $B_{ii} = x_i/D_{i3} + \sum_{k \ne i} x_k/D_{ik}$ and $B_{ij} = -x_i (1/D_{ij} - 1/D_{i3})$.
#   With $N_3 = 0$ the convective flux follows from $J_3 + x_3 N_t = 0$:
#   $N_t = (J_1 + J_2)/x_3$ and $N_i = J_i + x_i N_t$.
# - **Exact matrix solution** (Eqs 8.3.4-8.3.14), $\eta = z/l$:
#   $d(y)/d\eta = [\Phi](y) + (\phi)$, with $\Phi_{ii} = N_i l/(c_t D_{i3}) + \sum_{k \ne i} N_k l/(c_t D_{ik})$,
#   $\Phi_{ij} = -N_i l\,(1/D_{ij} - 1/D_{i3})/c_t$, $\phi_i = -N_i l/(c_t D_{i3})$.
#   The profile is $(y - y_0) = [\exp(\Phi\eta) - I][\exp(\Phi) - I]^{-1}(y_\delta - y_0)$ and the two
#   fluxes solve $(y_\delta - y_0) = [\exp(\Phi) - I]((y_0) + [\Phi]^{-1}(\phi))$.
# - **Stagnant air** (p. 204): for Stefan diffusion the rate factor $\ln(y_{3\delta}/y_{30})$ is an exact
#   eigenvalue of $[\Phi]$ "regardless of the values" of the $D_{ij}$. Summing the rows of $[\Phi]$ shows
#   it: summing the vapour balances gives $y_3 = y_{30}^{1-\eta}$ for the page's zero-vapour top
#   boundary, independent of the constant pair diffusivities. The air points can check this predicted profile
#   shape.
# - **Effective-diffusivity route** (Eqs 8.6.2-8.6.8, 6.1.13): $(y_i - y_{i0})/(y_{i\delta} - y_{i0}) =
#   (e^{\Phi_i \eta} - 1)/(e^{\Phi_i} - 1)$, $\Phi_i = N_t l/(c_t D_{i,eff})$, $J_{i0} = c_t k_i \Xi_i
#   (y_{i0} - y_{i\delta})$, $\Xi = \Phi/(e^{\Phi} - 1)$, $k_i = D_{i,eff}/l$, with the dilute limit
#   $D_{i,eff} = D_{i3}$ (Example 8.6.1) and the bootstrap $N_i = J_{i0} + y_{i0} N_t$, $N_t = N_1 + N_2$
#   at the interface (Eq 8.6.4 is "at $\eta = 0$"). Wilke's rule (Eq 6.1.14, derived for one species that
#   moves through stagnant ones, p. 126) replaces $D_{i,eff}$ in the same route. The page takes the arithmetic
#   mean of the interface and top compositions as the "suitably averaged composition" the book asks for
#   (p. 205), and the table adds the interface composition as an extra line. Constant $D_{i,eff} = D_{i3}$
#   without the convective term gives linear profiles. Eq 8.6.11 has the same profiles, but its $D_{i,eff}$ is
#   defined by the molar flux (Eq 6.1.2, p. 206) and contains the convection, so the flux gaps of the linear
#   route below are not those of Eq 8.6.11. For
#   separate binary Stefan diffusion of one vapour with $y_{i\delta} = 0$, $1 - y_i = (1 - y_{i0})^{1-\eta}$
#   (Eqs 8.2.9, 8.2.18, 8.2.19).
# - **Friction removed** ($1/D_{12} = 0$, the page's own limit from the first equation): $dy_i/d\eta =
#   -y_3 N_i l/(c_t D_{i3})$. With zero vapour fractions at the top, $y_i = y_{i0}(1 - y_3(\eta))/(1 - y_{30})$
#   and $y_1/y_2 = y_{10}/y_{20}$ below the top, whatever the constant $D_{13}$ and $D_{23}$.
#
# | symbol | code |
# |---|---|
# | $c_t = P/(RT)$ | `cf.c_total(p)` |
# | $[\Phi]$, $(\phi)$, exact profile and fluxes | `cf.phi_matrix`, `cf.ms_fluxes`, `cf.ms_profile` |
# | Maxwell-Stefan ODEs by shooting (second route) | `cf.ms_shoot` |
# | effective-diffusivity route, Wilke | `cf.eff_fluxes`, `cf.eff_profile`, `cf.wilke_deff` |
# | friction-free, binary Stefan, linear | `cf.nofric_*`, `cf.binary_*`, `cf.linear_*` |
# | $[B]$ of the finite-volume flux | `model.ms_b_matrix` |
# | finite-volume tube | `model.StefanTube` |

# %% [markdown]
# ## Parameters and assumptions
#
# The printed model inputs from Examples 2.1.1 and 8.6.1 are stored as strings in
# `taylor-krishna-1993-printed.csv` and converted to SI in `closed_form.make_par`. Assumptions: steady state (the book argues the liquid
# level falls slowly: quasi-steady); ideal gas at constant $T$ and $P$, so $c_t$ and the $D_{ij}$ are
# constants (p. 22); air insoluble ($N_3 = 0$); the top composition is zero for both vapours
# (Example 8.6.1 prints 0.0, Example 2.1.1 says "essentially nothing"; the page uses 0). Neither
# example prints $c_t$ or $R$: **the page uses $c_t = P/(R T)$ with $P$ in Pa, $T$ in K and the
# CODATA 2018 value $R$ = 8.314462618 J/(mol K)**, and counts half-units of the last printed digit
# against that choice (R1). The two examples give no uncertainty for the three Maxwell-Stefan diffusivities.

# %%
# Parameters, each a printed string of the book (unit in the table), then SI in PAR.
@dataclass
class Cfg:
    """One reading of the paper, data and numerics: every break row is one change of this record."""
    p: dict = field(default_factory=lambda: PAR)
    reading: str = "fig25"             # which of the two readings of the markers
    air_shift: float = 0.0             # loader argument: air markers read at the bounding-box centre
    z_from_top: bool = False
    scale_se: bool = True              # chi2-scale the standard error of the ratio slope
    eff_bootstrap: str = "interface"   # composition of the convective term in Example 8.6.1
    shoot_rtol: float = 1e-12          # integrator tolerance of the shooting route
    nofric_inv12: float = 0.0          # 1/D_12 of the friction-free route [s/m2]
    fv: dict = field(default_factory=dict)       # StefanTube arguments of the ladder
    comp: dict = field(default_factory=dict)     # extra arguments of the round-off companion
    load: dict = field(default_factory=dict)     # extra arguments of the points loader
    compare: bool = True               # also judge the routes on the other reading of the markers
    other_air_shift: float = 0.0       # loader argument of that other reading


PRINTED = load_data("taylor-krishna-1993-printed.csv", page=PAGE, dtype=str,
                    keep_default_na=False).set_index("item")["printed"]
UNITS = load_data("taylor-krishna-1993-printed.csv", page=PAGE, dtype=str,
                  keep_default_na=False).set_index("item")["unit"]
PAR = cf.make_par(PRINTED)                       # SI constants from the printed strings
L_TUBE = PAR["L"]
print(f"{'item':9s} {'printed':>9s}  unit")
for k_ in PRINTED.index[:10]:
    print(f"{k_:9s} {PRINTED[k_]:>9s}  {UNITS[k_]}")
say("Total concentration $c_t = P/(R T)$ = <<ct:.4f>> mol/m3 (P = <<P:.0f>> Pa, T = <<T:.1f>> K, "
    "R = <<R:.9f>> J/(mol K)); path length l = <<L:.3f>> m; interface $y_3$ = <<y3:.3f>> (air).",
    ct=cf.c_total(PAR), P=PAR["P"], T=PAR["T"], R=PAR["R"], L=L_TUBE, y3=1.0 - PAR["y0"].sum())

# %% [markdown]
# ## The data
#
# `taylor-krishna-1993-fig2-5-carty-schrodt.csv`: the data points (several stations along the tube, three
# species each, no air marker at station 1; the counts are printed below) and the top boundary triangle (role
# `boundary`, not data). The
# coordinates are extracted from the native 600 ppi scan of the book's Figure 2.5 (p. 23) with a second,
# independent reading of the same points from Figure 8.11 (p. 208); the figure image is not reproduced.
# Each point carries its reading error (reproducibility, calibration and the position error times the local
# slope); the sidecar states that the error of the re-plot against the original measurements is unknown.
# The acetone and methanol boundary markers at the top overlap the axis and were not read. Statistics use
# the points as they are: **they are three series of one profile at seven stations, not independent draws**,
# so a t value ranks routes and is not a significance level. The data file belongs to this page; no other
# page's data are used.

# %%
DATA = load_data("taylor-krishna-1993-fig2-5-carty-schrodt.csv", page=PAGE)
CV = load_data("check_values.csv", page=PAGE).set_index("name")
for f_ in ("taylor-krishna-1993-printed.csv", "taylor-krishna-1993-fig2-5-carty-schrodt.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))
_d = DATA[DATA.role == "data"]
print(f"{len(_d)} data points at {_d.station.nunique()} stations; per species:")
print(_d.groupby("species").size().to_string())

# %% [markdown]
# ## PyMRM implementation
#
# `model.StefanTube` is the finite-volume tube. Unknowns: $x_1, x_2$ at the cell centres of a uniform grid,
# shape `(n_z, 2)` with space first. Both ends are Dirichlet in one `bc` dictionary pair
# (`a x_n + ... = d`, outward normal: here `a = 0`, `b = 1`, so $x$ equals the interface composition at
# $z = 0$ and the top composition at $z = l$). `construct_grad` gives the face gradients, face compositions
# are the mean of the two cells (the end faces take the boundary value), $(J)$ follows from $[B]$ at the face
# (the pattern of A4.9's `TwoBulbCell.flux`), the Stefan bootstrap $N_t = (J_1 + J_2)/x_3$ closes the air
# balance at every face, and `construct_div` (`nu = 0`, Cartesian) gives the cell balances $\nabla\cdot N = 0$.
# `NumJac` with a `[-1, 0, 1]` stencil on the space axis and the two species coupled in full builds the
# Jacobian; one `newton` solve with `success` checked. Operators are assembled once in `__init__`. The friction-free
# and equal-diffusivity variants are one argument (`inv_d12`, `d_ms`).
#
# **pymrm contributes the finite-volume model and its order study. The two vapour fluxes and midplane acetone
# mole fraction converge towards their closed-form values on the tested grids.** Every headline number below
# comes from the closed forms and the digitised points.

# %%
# %% [markdown]
# The study below collects every quantity of the page in one function of a `Cfg` record, so that each
# row of the break table is the same study with one defect injected through an argument.

# %%
PRINTED = load_data("taylor-krishna-1993-printed.csv", page=PAGE, dtype=str,
                    keep_default_na=False).set_index("item")["printed"]
PAR = cf.make_par(PRINTED)                       # SI constants from the printed strings
DATA = load_data("taylor-krishna-1993-fig2-5-carty-schrodt.csv", page=PAGE)
CV = load_data("check_values.csv", page=PAGE).set_index("name")
for f_ in ("taylor-krishna-1993-printed.csv", "taylor-krishna-1993-fig2-5-carty-schrodt.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))
NS = (20, 40, 80, 160, 320)                      # FV ladder, n_z = 20 * 2^k
ETAS = (0.25, 0.5, 0.75)
PERT = [(i, j, f_) for (i, j) in ((0, 1), (0, 2), (1, 2)) for f_ in (0.9, 1.1)]   # +-10 % in one D


def _context(cfg):
    """Shared quantities of one configuration: parameters, total concentration and the six routes."""
    p = cfg.p
    rs = cf.route_set(p, cfg.eff_bootstrap)
    return dict(p=p, ll=p["L"], ct=cf.c_total(p), rs=rs, n_ms=rs["ms"]["N"], n_eff=rs["eff"]["N"],
                n_nf=rs["nofric"]["N"], deff=rs["eff"]["deff"], nt_eff=rs["eff"]["nt"])


def _part_flux(cfg, M, c):
    """Closed-form fluxes, profiles and routes at the test condition (the check-value rows)."""
    p, ll, ct, rs, n_ms, n_eff, n_nf, deff, nt_eff = (c[k] for k in ("p", "ll", "ct", "rs", "n_ms", "n_eff", "n_nf", "deff", "nt_eff"))
    M["T_ct_mol_m3"] = ct
    M["T_ms_N1"], M["T_ms_N2"], M["T_ms_Nt"] = n_ms[0], n_ms[1], n_ms.sum()
    phi, _ = cf.phi_matrix(n_ms, p)
    for (i, j) in ((0, 0), (0, 1), (1, 0), (1, 1)):
        M[f"T_ms_Phi{i + 1}{j + 1}"] = phi[i, j]
    lam = np.sort(np.linalg.eigvals(phi).real)
    M["T_ms_lambda_slow"], M["T_ms_lambda_fast"] = lam[0], lam[1]
    M["T_ln_inv_y30"] = np.log(1.0 / (1.0 - p["y0"].sum()))
    for e in ETAS:
        y = rs["ms"]["profile"](e)
        t_ = f"{e:.2f}".replace("0.", "0p")
        M[f"T_ms_x1_eta{t_}"], M[f"T_ms_x2_eta{t_}"], M[f"T_ms_x3_eta{t_}"] = y
        M[f"T_ms_ratio12_eta{t_}"] = y[0] / y[1]
    g = rs["ms"]["dprofile"](1.0)
    M["T_ms_ratio12_top"] = (n_ms[0] / p["D"][0, 2]) / (n_ms[1] / p["D"][1, 2])
    M["_ratio_top_gradient"] = g[0] / g[1]
    M["T_eff_k1_m_s"], M["T_eff_k2_m_s"] = deff[0] / ll, deff[1] / ll
    M["T_eff_N1"], M["T_eff_N2"] = n_eff
    M["T_eff_Phi1"], M["T_eff_Phi2"] = nt_eff * ll / (ct * deff[0]), nt_eff * ll / (ct * deff[1])
    M["T_eff_N1_relgap"], M["T_eff_N2_relgap"] = n_eff / n_ms - 1.0
    M["T_nf_N1"], M["T_nf_N2"] = n_nf
    M["T_nf_N1_relgap"], M["T_nf_N2_relgap"] = n_nf / n_ms - 1.0
    M["T_nf_ratio12"] = p["y0"][0] / p["y0"][1]
    n_w = rs["wilke"]["N"]
    M["T_wilke_D1_m2_s"], M["T_wilke_D2_m2_s"] = rs["wilke"]["deff"]
    M["T_wilke_N1"], M["T_wilke_N2"] = n_w
    M["T_lin_N1"], M["T_lin_N2"] = rs["linear"]["N"]
    M["T_bin_N1"], M["T_bin_N2"] = rs["binary"]["N"]
    M["wilke_N1_gap"], M["wilke_N2_gap"] = n_w / n_ms - 1.0
    # the same rule at the interface composition: the extra line of the route table
    n_wi = rs["wilke_interface"]["N"]
    M["T_wilke_if_D1_m2_s"], M["T_wilke_if_D2_m2_s"] = rs["wilke_interface"]["deff"]
    M["T_wilke_if_N1"], M["T_wilke_if_N2"] = n_wi
    M["wilke_if_N1_gap"], M["wilke_if_N2_gap"] = n_wi / n_ms - 1.0
    # equal diffusivities (E14): the effective route is exact by construction
    d_eq = np.full((3, 3), p["D"][0, 2])
    np.fill_diagonal(d_eq, 0.0)
    p_eq = dict(p, D=d_eq)
    n_eq_ms = cf.ms_fluxes(p_eq)
    n_eq_eff, _ = cf.eff_fluxes(np.array([d_eq[0, 2], d_eq[1, 2]]), p_eq, cfg.eff_bootstrap)
    M["EQ_N1"], M["EQ_N2"] = n_eq_eff
    M["eq_d_gap"] = float(np.max(np.abs(n_eq_eff / n_eq_ms - 1.0)))
    # a common scale of all D (or of c_t) scales every flux and no profile (structural)
    p_s = dict(p, D=1.37 * p["D"])
    n_s = cf.ms_fluxes(p_s, guess=1.37 * n_ms)
    M["scale_flux_gap"] = float(np.max(np.abs(n_s / (1.37 * n_ms) - 1.0)))
    M["scale_profile_gap"] = max(float(np.max(np.abs(cf.ms_profile(n_s, e, p_s) - rs["ms"]["profile"](e))))
                                 for e in (0.3, 0.7))


def _part_printed(cfg, M, c):
    """Printed numbers in half-units and the concentration window."""
    p, ll, ct, rs, n_ms, n_eff, n_nf, deff, nt_eff = (c[k] for k in ("p", "ll", "ct", "rs", "n_ms", "n_eff", "n_nf", "deff", "nt_eff"))
    rows = dict(ms_N1=("N1_ms", n_ms[0]), ms_N2=("N2_ms", n_ms[1]), eff_N1=("N1_eff", n_eff[0]),
                eff_N2=("N2_eff", n_eff[1]), eff_Phi1=("Phi1_eff", nt_eff * ll / (ct * deff[0])),
                eff_Phi2=("Phi2_eff", nt_eff * ll / (ct * deff[1])),
                eff_k1_mm_s=("k1_eff", deff[0] / ll * 1e3), eff_k2_mm_s=("k2_eff", deff[1] / ll * 1e3))
    hu = {k: cf.half_units(v, PRINTED[s]) for k, (s, v) in rows.items()}
    for k, v in hu.items():
        M[f"T_halfunits_{k}"] = v
    M["_hu"] = hu
    fl = [rows[k] for k in ("ms_N1", "ms_N2", "eff_N1", "eff_N2")]
    hw = lambda s: 0.5 * float(Decimal(1).scaleb(Decimal(s).as_tuple().exponent))
    M["T_ct_window_lo"] = max((float(PRINTED[s]) - hw(PRINTED[s])) / v for s, v in fl) * ct
    M["T_ct_window_hi"] = min((float(PRINTED[s]) + hw(PRINTED[s])) / v for s, v in fl) * ct
    a = np.abs(np.array(list(hu.values())))
    M["r1_n_printed"] = len(hu)
    M["r1_n_within"], M["r1_n_within__margin"] = int(np.sum(a <= 1.0)), float(np.min(np.abs(a - 1.0)))


def _part_sep(cfg, M, c):
    """Largest profile differences between routes and under +10 % in one diffusivity."""
    p, ll, ct, rs, n_ms, n_eff, n_nf, deff, nt_eff = (c[k] for k in ("p", "ll", "ct", "rs", "n_ms", "n_eff", "n_nf", "deff", "nt_eff"))
    for k, nm in enumerate(("acetone", "methanol", "air")):
        f_ = lambda e: rs["ms"]["profile"](e) - rs["eff"]["profile"](e)
        df_ = lambda e: rs["ms"]["dprofile"](e) - rs["eff"]["dprofile"](e)
        M[f"T_sep_ms_eff_max_{nm}"], M[f"T_sep_ms_eff_eta_{nm}"] = cf.max_sep(f_, df_, k)
    f_ = lambda e: rs["ms"]["profile"](e) - rs["nofric"]["profile"](e)
    df_ = lambda e: rs["ms"]["dprofile"](e) - rs["nofric"]["dprofile"](e)
    M["T_sep_ms_nf_max"], M["T_sep_ms_nf_eta"] = cf.max_sep(f_, df_, 0)
    for (i, j) in ((0, 1), (0, 2), (1, 2)):
        p2 = cf.with_d(p, i, j, 1.1)
        n2 = cf.ms_fluxes(p2, guess=n_ms)
        f_ = lambda e: cf.ms_profile(n2, e, p2) - rs["ms"]["profile"](e)
        df_ = lambda e: cf.ms_dprofile(n2, e, p2) - rs["ms"]["dprofile"](e)
        tag = f"D{i + 1}{j + 1}x1p1"
        M[f"T_sens_maxprof_{tag}"], _ = cf.max_sep(f_, df_, 0)
        M[f"T_sens_N1_{tag}"], M[f"T_sens_N2_{tag}"] = n2 / n_ms - 1.0


def _part_data(cfg, M, c):
    """Residuals of the six routes on the points, counts and closure."""
    p, ll, ct, rs, n_ms, n_eff, n_nf, deff, nt_eff = (c[k] for k in ("p", "ll", "ct", "rs", "n_ms", "n_eff", "n_nf", "deff", "nt_eff"))
    pts = cf.load_points(DATA, cfg.reading, cfg.air_shift, cfg.z_from_top, ll, **cfg.load)
    M["D_n_data"] = len(pts.z)
    other = cf.load_points(DATA, "fig811" if cfg.reading == "fig25" else "fig25", 0.0, cfg.z_from_top, ll,
                           **{k_: v_ for k_, v_ in cfg.load.items() if k_ != "u_const"})
    M["D_reading_diff_rms"] = cf.rms(pts.x - other.x)
    M["D_read_err_rms"] = cf.rms(pts.u)
    res = {nm: cf.residuals(rs[nm]["profile"], pts, ll) for nm in cf.ROUTE_NAMES}
    for nm in cf.ROUTE_NAMES:
        M[f"D_rms_{nm}"] = cf.rms(res[nm])
    res_wi = cf.residuals(rs["wilke_interface"]["profile"], pts, ll)
    M["D_rms_wilke_if"] = cf.rms(res_wi)
    M["D_paired_t_wilke_if"] = cf.paired_t(res_wi, res["ms"])
    for nm in ("linear", "binary"):
        M["D_station_n"] = len(np.unique(pts.station))
        M[f"D_station_t_{nm}"] = cf.station_t(res[nm], res["ms"], pts.station)
        M[f"D_count_farther_{nm}"] = int(np.sum(np.abs(res[nm]) > np.abs(res["ms"])))
    for i, sp in enumerate(cf.SPECIES):
        M[f"D_rms_ms_{sp}"] = cf.rms(res["ms"][pts.k == i])
        M[f"D_mean_resid_ms_{sp}"] = float(np.mean(res["ms"][pts.k == i]))
    ru = np.abs(res["ms"]) / pts.u                     # |residual| in reading errors
    M["D_count_within_2u_ms"] = int(np.sum(ru <= 2.0))
    M["D_count_within_u_ms"], M["D_count_within_u_ms__margin"] = int(np.sum(ru <= 1.0)), float(np.min(np.abs(ru - 1.0)))
    M["resid_u_below_2"] = float(ru[ru <= 2.0].max()) if np.any(ru <= 2.0) else np.nan
    M["resid_u_above_2"] = float(ru[ru > 2.0].min()) if np.any(ru > 2.0) else np.nan
    for nm in ("nofric", "eff", "wilke", "binary", "linear"):
        M[f"D_paired_t_{nm}"] = cf.paired_t(res[nm], res["ms"])
        M[f"D_series_t_{nm}"] = cf.series_t(res[nm], res["ms"], pts.k)
        for i, sp in enumerate(cf.SPECIES):
            M[f"mean_dr2_{nm}_{sp}"] = float(cf.series_means(res[nm], res["ms"], pts.k)[i])
            if nm == "nofric" and sp == "air":      # equal to round-off: keep the magnitude
                M[f"mean_dr2_{nm}_{sp}"] = abs(M[f"mean_dr2_{nm}_{sp}"])
    sums, used = cf.closure(pts)
    M["D_n_complete_stations"] = len(sums)
    M["D_closure_mean_excess"], M["D_closure_sd"] = float(sums.mean() - 1.0), float(sums.std(ddof=1))
    return pts, res


def _part_verdict(cfg, M, c, pts, res):
    """The page's verdict rule: D_D from +-10 % in one diffusivity."""
    p, ll, ct, rs, n_ms, n_eff, n_nf, deff, nt_eff = (c[k] for k in ("p", "ll", "ct", "rs", "n_ms", "n_eff", "n_nf", "deff", "nt_eff"))
    # ---- the verdict rule: D_D from +-10 % in one diffusivity
    dd = {nm: 0.0 for nm in cf.ROUTE_NAMES}
    slopes_ms = []
    for (i, j, f_) in PERT:
        p2 = cf.with_d(p, i, j, f_)
        rs2 = cf.route_set(p2, cfg.eff_bootstrap)
        for nm in cf.ROUTE_NAMES:
            r2 = cf.rms(cf.residuals(rs2[nm]["profile"], pts, ll))
            dd[nm] = max(dd[nm], abs(r2 - M[f"D_rms_{nm}"]))
        fn_ms = lambda e, rs2=rs2: rs2["ms"]["profile"](e)[0] / rs2["ms"]["profile"](e)[1]
        slopes_ms.append(cf.ratio_fingerprint(pts, dict(ms=fn_ms), ll, cfg.scale_se)["route"]["ms"])
    summary = {nm: dict(rms=M[f"D_rms_{nm}"], means=cf.series_means(res[nm], res["ms"], pts.k),
                        t=cf.paired_t(res[nm], res["ms"]) if nm != "ms" else 0.0, dd=dd[nm])
               for nm in cf.ROUTE_NAMES}
    summary["_read"], summary["_dd_ms"] = M["D_read_err_rms"], dd["ms"]
    V = cf.verdicts(summary)
    M["_verdicts"] = V
    M["_slopes_ms"] = slopes_ms
    for nm, v in V.items():
        M[f"verdict_{nm}"], M[f"verdict_{nm}__margin"] = v["label"], v["margin"]
        M[f"dd_{nm}"] = dd[nm]
    M["dd_ms"] = dd["ms"]
    for nm in ("nofric", "eff", "wilke"):      # rms of the rms gap is at most the rms distance between the two curves
        M[f"D_curve_gap_{nm}"] = cf.rms(res["ms"] - res[nm])
        M[f"D_gap_threshold_{nm}"] = 3.0 * (M["D_read_err_rms"] + max(dd[nm], dd["ms"]))
    if cfg.compare:       # the same rule on the independent reading of the same markers
        M2 = {}
        study(replace(cfg, reading="fig811" if cfg.reading == "fig25" else "fig25", compare=False,
                      air_shift=cfg.other_air_shift), ("data",), M2)
        M["n_labels_same_other_reading"] = sum(M2[f"verdict_{nm}"] == M[f"verdict_{nm}"] for nm in cf.ROUTE_NAMES
                                               if nm != "ms")
        M["_verdict_pattern_other"] = M2["verdict_pattern"]
        M["_rms_other"] = {nm: M2[f"D_rms_{nm}"] for nm in cf.ROUTE_NAMES}
    M["n_fail"] = sum(v["label"] == "FAILS" for v in V.values())
    M["verdict_pattern"] = " ".join(f"{nm}:{'F' if v['label'] == 'FAILS' else 'N'}" for nm, v in V.items())
    M["verdict_pattern__margin"] = min(v["margin"] for nm, v in V.items() if nm != "nofric")


def _part_fingerprint(cfg, M, c, pts, res):
    """The acetone/methanol ratio against z and its weighted slope."""
    p, ll, ct, rs, n_ms, n_eff, n_nf, deff, nt_eff = (c[k] for k in ("p", "ll", "ct", "rs", "n_ms", "n_eff", "n_nf", "deff", "nt_eff"))
    # ---- the interaction fingerprint
    ratio = lambda f_: (lambda e: f_(e)[0] / f_(e)[1])
    fp = cf.ratio_fingerprint(pts, {nm: ratio(rs[nm]["profile"]) for nm in ("ms", "eff", "nofric")}, ll,
                              cfg.scale_se)
    M["D_ratio_n_stations"] = fp["n"]
    M["D_ratio_slope_data_per_m"], M["D_ratio_slope_chi2"] = fp["slope"], fp["chi2"]
    M["D_ratio_slope_se_read_per_m"], M["D_ratio_slope_se_scaled_per_m"] = fp["se_read"], fp["se"]
    M["D_ratio_slope_ms_per_m"], M["D_ratio_slope_eff_per_m"] = fp["route"]["ms"], fp["route"]["eff"]
    M["nofric_ratio_slope"] = abs(fp["route"]["nofric"])
    M["D_ratio_t_friction"], M["t_read_only"] = fp["t"], fp["t_read"]
    M["D_ratio_t_vs_ms"] = (fp["slope"] - fp["route"]["ms"]) / fp["se"]
    M["D_ratio_t_friction_ols"] = cf.ratio_ols_t(fp["z"], fp["r"])
    pts1 = cf.load_points(DATA, cfg.reading, cfg.air_shift, cfg.z_from_top, ll, **dict(cfg.load, drop_incomplete=True))
    M["D_ratio_t_friction_no_st1"] = cf.ratio_fingerprint(pts1, {}, ll, cfg.scale_se)["t"]
    M["D_gap_ratio_binary"] = (M["D_rms_binary"] - M["D_rms_ms"]) / (M["D_read_err_rms"] + M["dd_ms"])
    M["D_ratio_slope_ms_band_lo"], M["D_ratio_slope_ms_band_hi"] = min(M["_slopes_ms"]), max(M["_slopes_ms"])
    M["interaction_verdict"] = "DECIDED" if abs(fp["t"]) >= 3.0 else "UNDECIDED"
    M["interaction_verdict__margin"] = float(abs(abs(fp["t"]) - 3.0))
    M["_fp"], M["_pts"], M["_res"] = fp, pts, res


def _part_v1(cfg, M, c):
    """Second routes: shooting, augmented exponential, closed-form identities."""
    p, ll, ct, rs, n_ms, n_eff, n_nf, deff, nt_eff = (c[k] for k in ("p", "ll", "ct", "rs", "n_ms", "n_eff", "n_nf", "deff", "nt_eff"))
    ns_, sol = cf.ms_shoot(p, rtol=cfg.shoot_rtol)
    M["v1_ms_vs_shoot"] = float(np.max(np.abs(n_ms / ns_ - 1.0)))
    M["v1_profile_vs_shoot"] = float(max(
        np.max(np.abs(rs["ms"]["profile"](e)[:2] / sol.sol(e * ll) - 1.0)) for e in ETAS))
    M["v1_eff_vs_shoot"] = float(np.max(np.abs(n_eff / cf.eff_shoot(deff, p, rtol=cfg.shoot_rtol) - 1.0)))
    M["v1_e5_vs_e6"] = float(max(np.max(np.abs(cf.ms_profile(n_ms, e, p) - cf.ms_profile_aug(n_ms, e, p)))
                                 for e in (0.2, 0.5, 0.8)))
    inv0 = cfg.nofric_inv12
    n6 = cf.ms_fluxes(p, inv12=inv0, guess=(1.5e-3, 3.5e-3), form="e6")
    M["v1_nf_vs_e6"] = float(np.max(np.abs(n_nf / n6 - 1.0)))
    ns_nf, _ = cf.ms_shoot(p, inv12=inv0, guess=(1.5e-3, 3.5e-3), rtol=cfg.shoot_rtol)
    M["v1_nf_vs_shoot"] = float(np.max(np.abs(n_nf / ns_nf - 1.0)))
    M["v1_air_profile_gap"] = float(max(abs(rs["ms"]["profile"](e)[2] - (1.0 - p["y0"].sum()) ** (1 - e))
                                        for e in (0.25, 0.5, 0.75)))
    M["v1_slow_eigenvalue_gap"] = float(abs(np.sort(np.linalg.eigvals(cf.phi_matrix(n_ms, p)[0]).real)[0]
                                            / np.log(1.0 / (1.0 - p["y0"].sum())) - 1.0))
    M["v1_ratio_top_gap"] = float(abs(M["T_ms_ratio12_top"] / (rs["ms"]["dprofile"](1.0)[0] / rs["ms"]["dprofile"](1.0)[1]) - 1.0)) \
        if "T_ms_ratio12_top" in M else np.nan


def _part_fv(cfg, M, c):
    """Finite-volume ladder, orders, round-off companion and friction-free flatness."""
    p, ll, ct, rs, n_ms, n_eff, n_nf, deff, nt_eff = (c[k] for k in ("p", "ll", "ct", "rs", "n_ms", "n_eff", "n_nf", "deff", "nt_eff"))
    mk = lambda n, **kw: StefanTube(p["D"], ll, ct, p["y0"], p["yd"], n_z=n, **{**cfg.fv, **kw})
    lad = ladder(mk, NS)
    exact = dict(n1=n_ms[0], n2=n_ms[1], xf1=rs["ms"]["profile"](0.5)[0])
    M["fv_nonuniformity"] = float(lad["nonuniformity"].max())
    for q in ("n1", "n2", "xf1"):
        st = observed_orders(lambda n, q=q: lad[q][NS.index(n)], NS)
        o = np.array(st["orders"])
        M[f"fv_{q}_order_min"], M[f"fv_{q}_order_max"] = float(o.min()), float(o.max())
        M[f"fv_{q}_gap_over_err"] = float(abs(st["extrapolated"] - exact[q]) / st["error_estimate"])
        M[f"_fv_{q}_orders"] = o
    M["fv_n1_relerr_nz320"] = float(abs(lad["n1"][-1] / n_ms[0] - 1.0))
    M["fv_n1_relerr_nz20"] = float(abs(lad["n1"][0] / n_ms[0] - 1.0))
    # round-off companion: the finest grid again, tighter-or-looser tolerance and another ordering
    tube = mk(NS[-1], **{"tol": 1e-10, "permc_spec": "MMD_ATA", **cfg.comp})
    x = tube.solve()
    nf = tube.flux(x)
    comp = max(abs(nf[0, 0] - lad["n1"][-1]) / abs(lad["n1"][-1] - lad["n1"][-2]),
               abs(nf[0, 1] - lad["n2"][-1]) / abs(lad["n2"][-1] - lad["n2"][-2]),
               abs(tube.face_values(x)[NS[-1] // 2, 0] - lad["xf1"][-1]) / abs(lad["xf1"][-1] - lad["xf1"][-2]))
    M["fv_companion_over_finest"] = float(comp)
    # friction removed: the vapour ratio is the interface ratio at every cell and face
    dev = []
    for n in (20, 80):
        t0 = mk(n, inv_d12=cfg.nofric_inv12)
        x0 = t0.solve()
        for xx in (x0, t0.face_values(x0)[:-1]):      # the top face has y1 = y2 = 0
            dev.append(float(np.max(np.abs(xx[:, 0] / xx[:, 1] / (p["y0"][0] / p["y0"][1]) - 1.0))))
    M["fv_nofric_ratio_dev"] = float(max(dev))


def study(cfg, parts, M):
    """Fill ``M`` with the quantities of the listed ``parts`` at the configuration ``cfg``."""
    c = _context(cfg)
    for name in ("flux", "printed", "sep", "v1", "fv"):
        if name in parts:
            globals()["_part_" + name](cfg, M, c)
    if "data" in parts:
        pts, res = _part_data(cfg, M, c)
        _part_verdict(cfg, M, c, pts, res)
        _part_fingerprint(cfg, M, c, pts, res)
    return M

# %% [markdown]
# ### Check values
#
# Before any claim, the page's functions are checked against values computed by a second route
# (`data/check_values.csv`: numpy and scipy, written apart from this page, the Maxwell-Stefan ODEs integrated
# and shot on the fluxes, closed forms and extremum roots by independent code). Every row must agree within its
# own tolerance. `closed_form.py` is a port of that script, so these rows catch transcription errors; the
# independent routes are the shooting (V1) and the finite-volume model (V2).

# %%
BASE = {}
study(Cfg(), ("flux", "printed", "sep", "data", "v1", "fv"), BASE)
# the independent check values of the Wilke route are for the interface composition
CV_ALIAS = {"T_wilke_D1_m2_s": "T_wilke_if_D1_m2_s", "T_wilke_D2_m2_s": "T_wilke_if_D2_m2_s",
            "T_wilke_N1": "T_wilke_if_N1", "T_wilke_N2": "T_wilke_if_N2", "D_rms_wilke": "D_rms_wilke_if",
            "D_paired_t_wilke": "D_paired_t_wilke_if"}
CVC = {k: BASE[CV_ALIAS.get(k, k)] for k in CV.index}
DEV = assert_check_values(CVC, page=PAGE)
say("Check values: <<n:d>> of <<t:d>> rows agree within their own tolerance (worst relative deviation <<d:.1e>>).",
    n=len(DEV), t=len(CV), d=max(abs(v) for v in DEV.values()))

# %% [markdown]
# ## Results
#
# ### R1: the printed fluxes (Example 2.1.1 p. 22; Example 8.6.1 p. 207)

# %%
B = BASE
HU = B["_hu"]
say("At $c_t$ = <<ct:.4f>> mol/m3 the closed form gives the Maxwell-Stefan fluxes $N_1$ = <<n1:.4e>> and $N_2$ = "
    "<<n2:.4e>> mol/(m2 s) (printed <<p1>> and <<p2>>), and Example 8.6.1's effective route <<e1:.4e>> and "
    "<<e2:.4e>> (printed <<q1>> and <<q2>>). Of the <<n:d>> printed outputs checked from the two examples, the "
    "recomputation at this $c_t$ matches <<k:d>> within half a unit of their last printed digit. The outputs "
    "outside that tolerance are <<miss>>. A $c_t$ between <<lo:.5f>> and "
    "<<hi:.5f>> mol/m3 would put all four printed fluxes inside; the window lies <<w1:.1f>> to <<w2:.1f>> "
    "parts in 10 000 below $P/(R T)$. The page does not know the cause (the examples print neither $c_t$ "
    "nor $R$) and does not pick one. Example 8.6.1 calls its fluxes \"in excellent agreement\" with the exact "
    "ones (p. 207) and cautions that \"The good results obtained here must be considered to be somewhat "
    "fortuitous; the fluxes computed with other effective diffusivity formulas are not as good as those given "
    "above\" (pp. 207-208). The recomputed effective-route fluxes differ from the Maxwell-Stefan fluxes by "
    "<<g1:+.2f>> % and <<g2:+.2f>> %.",
    ct=B["T_ct_mol_m3"], n1=B["T_ms_N1"], n2=B["T_ms_N2"], p1=PRINTED["N1_ms"], p2=PRINTED["N2_ms"],
    e1=B["T_eff_N1"], e2=B["T_eff_N2"], q1=PRINTED["N1_eff"], q2=PRINTED["N2_eff"], n=len(HU),
    k=B["r1_n_within"],
    miss=", ".join(f"{k_} printed {PRINTED[s_]} ({HU[k_]:+.2f} half-units)" for k_, s_ in
                   dict(ms_N1="N1_ms", ms_N2="N2_ms", eff_N1="N1_eff", eff_N2="N2_eff", eff_Phi1="Phi1_eff",
                        eff_Phi2="Phi2_eff", eff_k1_mm_s="k1_eff", eff_k2_mm_s="k2_eff").items() if abs(HU[k_]) > 1), lo=B["T_ct_window_lo"], hi=B["T_ct_window_hi"],
    w1=1e4 * (1 - B["T_ct_window_hi"] / B["T_ct_mol_m3"]), w2=1e4 * (1 - B["T_ct_window_lo"] / B["T_ct_mol_m3"]),
    g1=100 * B["T_eff_N1_relgap"], g2=100 * B["T_eff_N2_relgap"])
print(f"{'printed number':16s} {'printed':>10s} {'half-units':>11s}")
for k_, (s_, _) in dict(ms_N1=("N1_ms", 0), ms_N2=("N2_ms", 0), eff_N1=("N1_eff", 0), eff_N2=("N2_eff", 0),
                        eff_Phi1=("Phi1_eff", 0), eff_Phi2=("Phi2_eff", 0), eff_k1_mm_s=("k1_eff", 0),
                        eff_k2_mm_s=("k2_eff", 0)).items():
    print(f"{k_:16s} {PRINTED[s_]:>10s} {HU[k_]:11.3f}")

# %% [markdown]
# ### R2: the profiles against the points (Figure 2.5, p. 23)

# %%
RS = cf.route_set(PAR)
PTS, RES = B["_pts"], B["_res"]
eta_ = np.linspace(0.0, 1.0, 241)
COL, MARK = dict(acetone="C0", methanol="C3", air="C2"), dict(acetone="s", methanol="o", air="^")
fig, ax = plt.subplots(figsize=(7.4, 4.6))
for k_, sp in enumerate(cf.SPECIES):
    ax.plot(eta_ * L_TUBE, [RS["ms"]["profile"](e)[k_] for e in eta_], color=COL[sp], label=f"{sp}, Maxwell-Stefan")
    ax.plot(eta_ * L_TUBE, [RS["eff"]["profile"](e)[k_] for e in eta_], "--", color=COL[sp], lw=1.0,
            label=f"{sp}, Example 8.6.1" if k_ == 0 else None)
    m_ = PTS.k == k_
    ax.errorbar(PTS.z[m_], PTS.x[m_], yerr=PTS.u[m_], fmt=MARK[sp], color=COL[sp], ms=5, capsize=2,
                label=f"{sp}, points (book's re-plot)")
ax.set_xlabel("distance from the liquid surface z [m]")
ax.set_ylabel("mole fraction")
ax.legend(fontsize=7, ncol=2, loc="upper center")
plt.show()
say("The Maxwell-Stefan curves, with nothing fitted, miss the <<n:d>> points by rms <<r:.4f>> in mole "
    "fraction (acetone <<ra:.4f>>, methanol <<rm:.4f>>, air <<rr:.4f>>); the mean residuals "
    "(point minus curve) are <<ma:+.4f>>, <<mm:+.4f>> and <<mr:+.4f>>. Within one reading error lie "
    "<<c1:d>> of <<n:d>> points and within two <<c2:d>> of <<n:d>> (the nearest points on either side are at "
    "<<b2:.2f>> and <<a2:.2f>> reading errors). With the specified endpoints, the air curve is "
    "$y_3 = y_{30}^{1-\\eta}$ for any constant pair diffusivities. The air series checks this predicted profile "
    "shape and has mean residual <<mr:+.4f>>. Across the <<nc:d>> stations with all three markers, the plotted "
    "mole fractions sum to 1 + <<ce:.4f>> on average "
    "(standard deviation <<cs:.4f>>): closure of the re-plotted points, not a model result. "
    "The page names no cause for the acetone offset or for the closure excess.",
    n=B["D_n_data"], r=B["D_rms_ms"], ra=B["D_rms_ms_acetone"], rm=B["D_rms_ms_methanol"], rr=B["D_rms_ms_air"],
    ma=B["D_mean_resid_ms_acetone"], mm=B["D_mean_resid_ms_methanol"], mr=B["D_mean_resid_ms_air"],
    c1=B["D_count_within_u_ms"], c2=B["D_count_within_2u_ms"], b2=B["resid_u_below_2"], a2=B["resid_u_above_2"],
    ce=B["D_closure_mean_excess"], cs=B["D_closure_sd"], nc=B["D_n_complete_stations"])

# %% [markdown]
# ### R3: six routes on the points
#
# A route **fails** when its paired t of $r^2 - r_{ms}^2$ is at least 3, all three series means of
# $r^2 - r_{ms}^2$ are positive (above $10^{-12}$), and its rms exceeds the Maxwell-Stefan rms by at least
# $3 (D_{read} + D_D)$, with $D_{read}$ the rms of the reading errors and $D_D$ the largest change of
# an rms under $\pm 10$ % in one pair diffusivity (of that route and of Maxwell-Stefan; zero for profiles
# that contain no diffusivity). Otherwise the route is **not separable** from Maxwell-Stefan; never "better".
# The rule was written in the build plan, with the planning numbers known.

# %%
say("The two FAILS labels hold for any t threshold up to <<tt:.2f>> and any gap factor up to <<gg:.1f>>.",
    tt=B["D_paired_t_binary"], gg=B["D_gap_ratio_binary"])

# %%
NAMES = dict(ms="Maxwell-Stefan", nofric="MS without 1-2 friction", eff="Example 8.6.1 (D13, D23)",
             wilke="Wilke D at mean composition", binary="binary Stefan per vapour", linear="no convection (linear)")
print(f"{'route':26s} {'N1':>9s} {'N2':>9s} {'N1 gap':>8s} {'N2 gap':>8s} {'rms':>7s} {'t':>6s} "
      f"{'mean dr2 (ac, me, air)':>31s}  verdict")
V_ = B["_verdicts"]
for nm, lab in NAMES.items():
    n_ = RS[nm]["N"]
    gap = 100 * (n_ / RS["ms"]["N"] - 1.0)
    t_ = B.get(f"D_paired_t_{nm}", 0.0)
    mu = [B.get(f"mean_dr2_{nm}_{s_}", 0.0) for s_ in cf.SPECIES]
    mu = [f"{x_:+10.1e}" if abs(x_) >= 1e-12 else f"{'(zero)':>10s}" for x_ in mu]    # round-off is not printed
    print(f"{lab:26s} {1e3 * n_[0]:9.4f} {1e3 * n_[1]:9.4f} {gap[0]:+7.2f}% {gap[1]:+7.2f}% "
          f"{B['D_rms_' + nm]:7.4f} {t_:+6.2f} {mu[0]}{mu[1]}{mu[2]}  "
          f"{V_[nm]['label'] if nm in V_ else '(reference)'}")
n_ = RS["wilke_interface"]["N"]
gap = 100 * (n_ / RS["ms"]["N"] - 1.0)
print(f"{'extra: Wilke D at interface':26s} {1e3 * n_[0]:9.4f} {1e3 * n_[1]:9.4f} {gap[0]:+7.2f}% {gap[1]:+7.2f}% "
      f"{B['D_rms_wilke_if']:7.4f} {B['D_paired_t_wilke_if']:+6.2f}")
print("fluxes in mmol/(m2 s); gaps against Maxwell-Stefan")
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
for k_, sp in enumerate(cf.SPECIES):
    m_ = PTS.k == k_
    for nm, lab in NAMES.items():
        axs[k_].plot(PTS.z[m_], RES[nm][m_], marker=".", lw=0.8, label=lab if k_ == 0 else None,
                     ls="--" if nm in ("binary", "linear") else "-")
    axs[k_].axhline(0.0, color="k", lw=0.6)
    axs[k_].set_title(sp)
    axs[k_].set_xlabel("z [m]")
axs[0].set_ylabel("point minus route")
fig.legend(fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
plt.show()
say("Rule inputs: $D_{read}$ = <<dr:.5f>>, $D_D$ of Maxwell-Stefan = <<dm:.5f>>, of Example 8.6.1 = <<de:.5f>>, of "
    "Wilke = <<dw:.5f>>. Verdicts: **<<pat>>** (F fails, N not separable; <<nf:d>> of 5 routes fail). The same "
    "rule on the independent Figure 8.11 reading gives the same label for <<ns:d>> of 5 routes (pattern <<po>>; "
    "the two readings differ by rms <<rd:.4f>>). The routes without the common total flux fail: the "
    "linear profiles (rms <<rl:.4f>>, t <<tl:+.2f>>) and the binary Stefan profiles (rms <<rb:.4f>>, t "
    "<<tb:+.2f>>). Maxwell-Stefan (rms <<rm:.4f>>), Maxwell-Stefan without the acetone-methanol friction "
    "(<<rn:.4f>>, t <<tn:+.2f>>), Example 8.6.1 (<<re:.4f>>, t <<te:+.2f>>) and Wilke diffusivities at the "
    "mean composition (<<rw:.4f>>, t <<tw:+.2f>>) are not separable by the rule at these points, although their fluxes differ from "
    "Maxwell-Stefan by <<fn1:+.1f>> % and <<fn2:+.1f>> %, <<fe1:+.2f>> % and <<fe2:+.2f>> %, <<fw1:+.1f>> % and "
    "<<fw2:+.1f>> %. The Wilke gaps depend on where the rule is evaluated: at the interface composition they are "
    "<<fi1:+.1f>> % and <<fi2:+.1f>> %, with rms <<ri:.4f>> and t <<ti:+.2f>> (the extra line of the table). The "
    "profile fit does not follow the flux error: with an acetone flux gap of <<fw1:+.0f>> % (mean) or "
    "<<fi1:+.0f>> % (interface), the Wilke profiles have rms <<rw:.4f>> and <<ri:.4f>>, against <<rm:.4f>> for "
    "Maxwell-Stefan. The points form three correlated series. With the series as the unit, t is "
    "<<sl:.2f>> for the linear and <<sb:.2f>> for the binary route (<<dof:d>> degrees of freedom); with the "
    "measuring station as the unit (<<nst:d>> stations) it is <<stl:.2f>> and <<stb:.2f>>, and <<cfl:d>> and "
    "<<cfb:d>> of the <<npt:d>> points lie farther from the linear and the binary route than from "
    "Maxwell-Stefan. The verdict "
    "uses the point-paired t, the rms gap and the sign in every series, so its t part leans on treating the "
    "points as independent. At the points the friction-free, Example 8.6.1 and Wilke profiles differ from "
    "Maxwell-Stefan by rms <<gn:.4f>>, <<ge:.4f>> and <<gw:.4f>>. The rms gap of a route cannot exceed these values, "
    "and the rule asks for <<tn_:.4f>>, <<te_:.4f>> and <<tw_:.4f>>. NOT SEPARABLE therefore means that these routes "
    "are too close for the rule. It is not a test that they passed. The friction-free and Maxwell-Stefan routes "
    "also predict the same air profile, so their air series can never meet the rule's sign condition. The vapour-ratio slope below is the separate friction comparison.",
    gn=B["D_curve_gap_nofric"], ge=B["D_curve_gap_eff"], gw=B["D_curve_gap_wilke"],
    tn_=B["D_gap_threshold_nofric"], te_=B["D_gap_threshold_eff"], tw_=B["D_gap_threshold_wilke"],
    dr=B["D_read_err_rms"], dm=B["dd_ms"], de=B["dd_eff"], dw=B["dd_wilke"], pat=B["verdict_pattern"],
    nf=B["n_fail"], ns=B["n_labels_same_other_reading"], po=B["_verdict_pattern_other"], rd=B["D_reading_diff_rms"],
    rl=B["D_rms_linear"], tl=B["D_paired_t_linear"], rb=B["D_rms_binary"], tb=B["D_paired_t_binary"],
    rm=B["D_rms_ms"], rn=B["D_rms_nofric"], tn=B["D_paired_t_nofric"], re=B["D_rms_eff"], te=B["D_paired_t_eff"],
    rw=B["D_rms_wilke"], tw=B["D_paired_t_wilke"], fn1=100 * B["T_nf_N1_relgap"], fn2=100 * B["T_nf_N2_relgap"],
    fe1=100 * B["T_eff_N1_relgap"], fe2=100 * B["T_eff_N2_relgap"], fw1=100 * B["wilke_N1_gap"],
    fw2=100 * B["wilke_N2_gap"], fi1=100 * B["wilke_if_N1_gap"], fi2=100 * B["wilke_if_N2_gap"],
    ri=B["D_rms_wilke_if"], ti=B["D_paired_t_wilke_if"],
    sl=B["D_series_t_linear"], sb=B["D_series_t_binary"], dof=len(cf.SPECIES) - 1,
    nst=B["D_station_n"], stl=B["D_station_t_linear"], stb=B["D_station_t_binary"],
    cfl=B["D_count_farther_linear"], cfb=B["D_count_farther_binary"], npt=B["D_n_data"])

# %% [markdown]
# ### R4: the interaction fingerprint
#
# With zero vapour fractions at the top, removing acetone-methanol friction makes $y_1/y_2$ constant below the
# top for any constant $D_{13}$ and $D_{23}$. With the printed diffusivities and friction included, the model
# ratio rises. The slope of the
# station ratios against $z$ (weighted least squares, weights from the reading errors, standard error scaled
# by $\sqrt{\chi^2/(n-2)}$ when that exceeds one) is the fingerprint. The interaction is **decided** only if
# the scaled $|slope/SE| \ge 3$.

# %%
FP = B["_fp"]
zz = np.linspace(0.0, L_TUBE, 241)
fig, ax = plt.subplots(figsize=(6.6, 4.0))
ax.errorbar(FP["z"], FP["r"], yerr=FP["u"], fmt="ko", capsize=2, label="points (book's re-plot)")
for nm, sty in (("ms", "-"), ("eff", "--"), ("nofric", ":")):
    ax.plot(zz, [RS[nm]["profile"](z / L_TUBE)[0] / RS[nm]["profile"](z / L_TUBE)[1] for z in zz[:-1]] + [np.nan],
            sty, label=NAMES[nm])
ax.set_xlabel("z [m]")
ax.set_ylabel("acetone / methanol")
ax.legend(fontsize=8)
plt.show()
say("The fitted slope of the data ratio is <<s:.3f>> 1/m. The weighted fit has $\\chi^2$ = <<c:.1f>> on <<d:d>> degrees of "
    "freedom, so the reading-only standard error <<sr:.3f>> 1/m is scaled to <<ss:.3f>> 1/m. The slope is "
    "<<t:.2f>> scaled standard errors from zero (reading-only: <<tr:.1f>>, which the scatter of the points does not "
    "support) and <<tm:+.2f>> from the Maxwell-Stefan slope <<sm:.3f>> 1/m. Example 8.6.1's slope is <<se:.3f>> 1/m; the "
    "friction-free slope is zero for any constant diffusivities (<<sn:.0e>> here), so no diffusivity uncertainty "
    "can produce a slope. Across the tested one-at-a-time changes of $-10$ % and $+10$ % in pair diffusivities, the "
    "Maxwell-Stefan slope ranges from <<lo:.3f>> to <<hi:.3f>> 1/m. Verdict: **<<v>>** (the margin to the |t| = 3 line is <<m:.2f>>). "
    "The label rests on station 1 and on the weights: without station 1 the same fit gives t = <<t1:.2f>>, and an "
    "equal-weight fit of all seven ratios gives <<to:.2f>>.",
    s=B["D_ratio_slope_data_per_m"], c=B["D_ratio_slope_chi2"], d=FP["dof"], sr=B["D_ratio_slope_se_read_per_m"],
    ss=B["D_ratio_slope_se_scaled_per_m"], t=B["D_ratio_t_friction"], tr=B["t_read_only"],
    tm=B["D_ratio_t_vs_ms"], sm=B["D_ratio_slope_ms_per_m"], se=B["D_ratio_slope_eff_per_m"],
    sn=abs(B["nofric_ratio_slope"]) + 1e-18, lo=B["D_ratio_slope_ms_band_lo"], hi=B["D_ratio_slope_ms_band_hi"],
    v=B["interaction_verdict"], m=B["interaction_verdict__margin"],
    t1=B["D_ratio_t_friction_no_st1"], to=B["D_ratio_t_friction_ols"])
say("On the model side, removing the friction changes the fluxes by <<f1:+.1f>> % and <<f2:+.1f>> % but the profiles by at "
    "most <<pm:.4f>> in mole fraction (at $\\eta$ = <<pe:.3f>>); $+10$ % in $D_{12}$ moves the profiles by at most "
    "<<s12:.4f>> (fluxes <<a12:+.2f>> % and <<b12:+.2f>> %), in $D_{13}$ by <<s13:.4f>> (<<a13:+.2f>> %, <<b13:+.2f>> %) "
    "and in $D_{23}$ by <<s23:.4f>> (<<a23:+.2f>> %, <<b23:+.2f>> %). A common scale of all $D$ or of $c_t$ moves "
    "no profile at all (<<sc:.0e>> here): the profiles carry ratios of diffusivities and never the flux level, "
    "so the printed diffusivities are not validated by the points. The page's reconstruction of the "
    "effective-diffusivity route differs from Maxwell-Stefan by at most <<se_:.4f>> (acetone), <<sm_:.4f>> (methanol) and <<sa_:.4f>> (air).",
    f1=100 * B["T_nf_N1_relgap"], f2=100 * B["T_nf_N2_relgap"], pm=B["T_sep_ms_nf_max"], pe=B["T_sep_ms_nf_eta"],
    s12=B["T_sens_maxprof_D12x1p1"], a12=100 * B["T_sens_N1_D12x1p1"], b12=100 * B["T_sens_N2_D12x1p1"],
    s13=B["T_sens_maxprof_D13x1p1"], a13=100 * B["T_sens_N1_D13x1p1"], b13=100 * B["T_sens_N2_D13x1p1"],
    s23=B["T_sens_maxprof_D23x1p1"], a23=100 * B["T_sens_N1_D23x1p1"], b23=100 * B["T_sens_N2_D23x1p1"],
    sc=B["scale_profile_gap"] + 1e-18, se_=B["T_sep_ms_eff_max_acetone"], sm_=B["T_sep_ms_eff_max_methanol"],
    sa_=B["T_sep_ms_eff_max_air"])

# %% [markdown]
# ## Validation
#
# **V1 second routes.** The checks compare the exact matrix fluxes and sampled vapour profiles with DOP853
# shooting, and sampled matrix profiles with the augmented exponential, which also holds for singular $[\Phi]$.
# Friction-free fluxes are compared with the augmented-exponential and shooting solutions at $1/D_{12} = 0$. The
# effective-route fluxes are compared with shooting. The checks also cover the stagnant-air identity and the
# equal-diffusivity flux limit, in which the effective route is exact by construction (Eqs 8.3.34-8.3.36,
# 6.1.12).

# %%
say("**V1.** Fluxes: exact solution against shooting <<a:.1e>> (relative; profiles at three positions <<b:.1e>>); "
    "effective route against shooting <<c:.1e>>; friction-free closed form against the augmented exponential "
    "<<d:.1e>> and against shooting <<e:.1e>>; exact solution against the augmented exponential <<f:.1e>> (an identity: "
    "one linear ODE, one matrix exponential). Stagnant air: the air profile differs from $y_{30}^{1-\\eta}$ by "
    "<<g:.1e>> and the slow eigenvalue of $[\\Phi]$ from $\\ln(1/y_{30})$ by <<h:.1e>> (structural). Equal "
    "diffusivities: the effective route is the exact one to <<i:.1e>>. A common scale of all $D$ scales the fluxes "
    "exactly (<<j:.1e>>) and leaves the profiles unchanged (<<k:.1e>>).",
    a=B["v1_ms_vs_shoot"], b=B["v1_profile_vs_shoot"], c=B["v1_eff_vs_shoot"], d=B["v1_nf_vs_e6"],
    e=B["v1_nf_vs_shoot"], f=B["v1_e5_vs_e6"], g=B["v1_air_profile_gap"], h=B["v1_slow_eigenvalue_gap"],
    i=B["eq_d_gap"], j=B["scale_flux_gap"], k=B["scale_profile_gap"])

# %% [markdown]
# **V2 finite-volume ladder.** For `StefanTube` on $n_z = 20 \cdot 2^k$, $k = 0 \ldots 4$, the two vapour fluxes at
# $z = 0$ and the acetone face mole fraction at $z = l/2$ are compared with the closed form using
# `observed_orders` (theory 2) and the Richardson value from the finest triple in units of its error estimate;
# the round-off companion is the finest grid solved again with a looser Newton tolerance and another column
# ordering, against the finest difference. The vapour ratio is checked at every cell centre, interior face and
# interface face on the two friction-free test grids.

# %%
CTOT = cf.c_total(PAR)
TUBE = lambda n, **kw: StefanTube(PAR["D"], L_TUBE, CTOT, PAR["y0"], PAR["yd"], n_z=n, **kw)
LAD = ladder(TUBE, NS)
fig, ax = plt.subplots(figsize=(5.4, 3.6))
ax.loglog(NS, np.abs(LAD["n1"] / RS["ms"]["N"][0] - 1.0), "o-", label="$N_1$ at z = 0")
ax.loglog(NS, np.abs(LAD["n2"] / RS["ms"]["N"][1] - 1.0), "s-", label="$N_2$ at z = 0")
ax.loglog(NS, 8e-4 * (NS[0] / np.array(NS)) ** 2, "k:", label="order 2")
ax.set_xlabel("cells $n_z$")
ax.set_ylabel("relative error against the closed form")
ax.legend()
plt.show()
say("**V2.** Observed orders over the three triples run from <<a1:.4f>> to <<a2:.4f>> for $N_1$, <<b1:.4f>> to "
    "<<b2:.4f>> for $N_2$, and <<c1:.4f>> to <<c2:.4f>> for the acetone face mole fraction at $l/2$ (theory 2). The Richardson values lie <<g1:.3f>>, "
    "<<g2:.3f>> and <<g3:.3f>> error estimates from the closed form. $N_1$ is <<e20:.2e>> (relative) from the closed "
    "form at $n_z$ = 20 and <<e320:.2e>> at 320. The round-off companion changes the finest values by <<cp:.1e>> of the "
    "finest difference. Maximum relative face-flux non-uniformity over the ladder is about <<nu:.0e>>. "
    "With friction removed, the maximum relative deviation of the vapour ratio from $y_{10}/y_{20}$ is about "
    "<<fr:.0e>> across the checked cell centres, interior faces and interface faces.",
    a1=B["fv_n1_order_min"], a2=B["fv_n1_order_max"], b1=B["fv_n2_order_min"], b2=B["fv_n2_order_max"],
    c1=B["fv_xf1_order_min"], c2=B["fv_xf1_order_max"], g1=B["fv_n1_gap_over_err"], g2=B["fv_n2_gap_over_err"],
    g3=B["fv_xf1_gap_over_err"], e20=B["fv_n1_relerr_nz20"], e320=B["fv_n1_relerr_nz320"],
    cp=B["fv_companion_over_finest"], nu=max(B["fv_nonuniformity"], 1e-16), fr=max(B["fv_nofric_ratio_dev"], 1e-16))

# %% [markdown]
# **V3 check values.** All rows of `data/check_values.csv` are reproduced within their tolerance. "Check values"
# above reports the number of agreeing rows and the worst relative deviation. A row the functions could not reproduce would stop the page.

# %% [markdown]
# ### The claims

# %%
HU_KEYS = [f"T_halfunits_{k}" for k in ("ms_N1", "ms_N2", "eff_N1", "eff_N2", "eff_Phi1", "eff_Phi2",
                                          "eff_k1_mm_s", "eff_k2_mm_s")]
ROUTES5 = ("nofric", "eff", "wilke", "binary", "linear")
SP3 = cf.SPECIES
CLAIMED = (
    ["T_ct_mol_m3", "T_ms_N1", "T_ms_N2", "T_eff_N1", "T_eff_N2", "T_eff_Phi1", "T_eff_Phi2"] + HU_KEYS
    + ["r1_n_printed", "r1_n_within", "T_ct_window_lo", "T_ct_window_hi", "T_eff_N1_relgap", "T_eff_N2_relgap",
       "T_nf_N1_relgap", "T_nf_N2_relgap", "wilke_N1_gap", "wilke_N2_gap",
       "wilke_if_N1_gap", "wilke_if_N2_gap", "D_rms_wilke_if", "D_paired_t_wilke_if"]
    + ["D_n_data", "D_reading_diff_rms", "D_read_err_rms", "D_rms_ms"]
    + [f"D_{q}_{r}" for q in ("curve_gap", "gap_threshold") for r in ("nofric", "eff", "wilke")]
    + [f"D_rms_ms_{s}" for s in SP3] + [f"D_mean_resid_ms_{s}" for s in SP3]
    + ["D_count_within_u_ms", "D_count_within_2u_ms", "resid_u_below_2", "resid_u_above_2", "D_n_complete_stations", "D_closure_mean_excess",
       "D_closure_sd"]
    + [f"D_rms_{r}" for r in ROUTES5] + [f"D_paired_t_{r}" for r in ROUTES5]
    + [f"mean_dr2_{r}_{s}" for r in ROUTES5 for s in SP3]
    + [f"dd_{r}" for r in ("ms", "eff", "wilke")] + ["verdict_pattern", "verdict_nofric",
                                                                          "D_series_t_linear", "D_series_t_binary", "D_station_t_linear", "D_station_t_binary",
                                                                          "D_count_farther_linear", "D_count_farther_binary", "n_fail", "n_labels_same_other_reading"]
    + ["D_ratio_n_stations", "D_ratio_slope_data_per_m", "D_ratio_slope_chi2", "D_ratio_slope_se_read_per_m",
       "D_ratio_slope_se_scaled_per_m", "D_ratio_slope_ms_per_m", "D_ratio_slope_eff_per_m", "D_ratio_t_friction",
       "D_ratio_t_friction_no_st1", "D_ratio_t_friction_ols", "D_gap_ratio_binary", "t_read_only", "D_ratio_t_vs_ms", "D_ratio_slope_ms_band_lo", "D_ratio_slope_ms_band_hi", "nofric_ratio_slope",
       "interaction_verdict", "T_ms_ratio12_top", "T_nf_ratio12", "T_sep_ms_nf_max", "T_sep_ms_nf_eta",
       "T_sep_ms_eff_max_acetone", "T_sep_ms_eff_max_methanol", "T_sep_ms_eff_max_air", "T_sep_ms_eff_eta_air"]
    + [f"T_sens_{q}_D{ij}x1p1" for ij in ("12", "13", "23") for q in ("maxprof", "N1", "N2")]
    + ["v1_ms_vs_shoot", "v1_profile_vs_shoot", "v1_eff_vs_shoot", "v1_nf_vs_shoot", "v1_nf_vs_e6", "v1_e5_vs_e6",
       "v1_air_profile_gap", "v1_slow_eigenvalue_gap", "v1_ratio_top_gap", "eq_d_gap", "scale_flux_gap",
       "scale_profile_gap"]
    + [f"fv_{q}_{s}" for q in ("n1", "n2", "xf1") for s in ("order_min", "order_max", "gap_over_err")]
    + ["fv_n1_relerr_nz320", "fv_n1_relerr_nz20", "fv_companion_over_finest", "fv_nonuniformity",
       "fv_nofric_ratio_dev"]
)
STRUCT = {
    "r1_n_printed": "the number of printed entries of the two examples that the page compares is fixed by the source",
    "nofric_ratio_slope": "without the acetone-methanol friction the vapour ratio is y10/y20 at every z, for any D13 and D23",
    "v1_e5_vs_e6": "the exact solution and the augmented exponential are one linear ODE integrated by the same matrix exponential",
    "v1_air_profile_gap": "the column sums of [Phi] make the air profile y30^(1-eta) for any diffusivities",
    "v1_slow_eigenvalue_gap": "ln(1/y30) is an exact eigenvalue of [Phi] for any diffusivities",
    "v1_ratio_top_gap": "the top ratio from the ODEs and from the exact gradients are one limit",
    "scale_flux_gap": "a common scale of all D scales every flux",
    "scale_profile_gap": "profiles depend on the groups N l/(c_t D) only, so a common scale of all D (or c_t) moves none",
    "mean_dr2_nofric_air": "the air profile is the same for the friction-free and the full Maxwell-Stefan route, so the two residuals coincide",
    "verdict_nofric": "the air series of the friction-free route equals that of Maxwell-Stefan exactly, so its "
                      "sign-in-every-series criterion is never met and no row can move the label",
    "fv_nonuniformity": "the flux is uniform because the cell balances are the Newton residual (rule 25)",
}
BOUNDS = {
    "mean_dr2_nofric_air": (None, 1e-12, "identity", None),
    "nofric_ratio_slope": (None, 1e-10, "identity", None),
    "v1_ms_vs_shoot": (None, 1e-10, "tolerance", "shooting at rtol 1e-12"),
    "v1_profile_vs_shoot": (None, 1e-9, "tolerance", "shooting at rtol 1e-12"),
    "v1_eff_vs_shoot": (None, 1e-10, "tolerance", "shooting at rtol 1e-12"),
    "v1_nf_vs_shoot": (None, 1e-10, "tolerance", "shooting at rtol 1e-12"),
    "v1_nf_vs_e6": (None, 1e-10, "identity", None),
    "v1_e5_vs_e6": (None, 1e-12, "identity", None),
    "v1_air_profile_gap": (None, 1e-12, "identity", None),
    "v1_slow_eigenvalue_gap": (None, 1e-12, "identity", None),
    "v1_ratio_top_gap": (None, 1e-10, "identity", None),
    "eq_d_gap": (None, 1e-10, "identity", None),
    "scale_flux_gap": (None, 1e-10, "identity", None),
    "scale_profile_gap": (None, 1e-10, "identity", None),
    "fv_nonuniformity": (None, 1e-10, "identity", None),
    "fv_nofric_ratio_dev": (None, 1e-10, "identity", None),
    "fv_companion_over_finest": (None, 1e-2, "chosen", "round-off 100 times below the finest difference"),
}
for q in ("n1", "n2", "xf1"):
    BOUNDS[f"fv_{q}_order_min"] = BOUNDS[f"fv_{q}_order_max"] = (1.9, 2.1, "theory", "second-order face gradients and face means")
    BOUNDS[f"fv_{q}_gap_over_err"] = (None, 10.0, "chosen", "extrapolated value within ten error estimates of the closed form")
COUNT_MARGIN = 0.02
RTOL = 1e-6


def register(M):
    for name in CLAIMED:
        v = M[name]
        if name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, structural=name in STRUCT,
                         note=STRUCT.get(name, note))
        elif name in STRUCT and isinstance(v, (int, str)):
            claims.exact(name, v, structural=True, note=STRUCT[name])
        elif name + "__margin" in M:
            claims.exact(name, v, margin=M[name + "__margin"], min_margin=COUNT_MARGIN)
        elif isinstance(v, (int, str)):
            claims.exact(name, v)
        else:
            claims.value(name, v, rtol=RTOL)

register(BASE)
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# Every non-structural number registered above has a row that moves it. Each row injects one defect through the
# `Cfg` record (a reading of the paper, a loader argument, a method or grid setting) and reruns the whole study;
# the claims it fails are counted. Only finite values are recorded; a part that raises is reported separately.
# The first row drops the Stefan bootstrap from the finite-volume model; the swap of $D_{13}$ and $D_{23}$ and of
# the interface composition move the physics; reading $T$ as degrees Celsius in $c_t$ rescales the vapour fluxes and leaves the model profiles unchanged.

# %%
def d_swapped(p):
    d = p["D"].copy()
    d[0, 2], d[2, 0], d[1, 2], d[2, 1] = p["D"][1, 2], p["D"][1, 2], p["D"][0, 2], p["D"][0, 2]
    return dict(p, D=d)


C0 = Cfg()
DEFECTS = [
    ("N3 bootstrap dropped in the FV model (N_t = 0)", replace(C0, fv=dict(bootstrap=False))),
    ("D13 and D23 swapped", replace(C0, p=d_swapped(PAR))),
    ("interface composition swapped (acetone and methanol)", replace(C0, p=dict(PAR, y0=PAR["y0"][::-1].copy()))),
    ("T = 328.5 read as degC in c_t", replace(C0, p=dict(PAR, T=PAR["T"] + 273.15))),
    ("z measured from the tube top", replace(C0, z_from_top=True)),
    ("air triangles read at the bounding-box centre (+0.0086)", replace(C0, air_shift=0.0086)),
    ("FV face composition from the cell below (upwind)", replace(C0, fv=dict(face="upwind"))),
    ("FV end-face composition from the adjacent cell", replace(C0, fv=dict(boundary_face="cell"))),
    ("Example 8.6.1 bootstrap at the top composition", replace(C0, eff_bootstrap="top")),
    ("standard error of the ratio slope not chi2-scaled", replace(C0, scale_se=False)),
    ("D12 divided by 3", replace(C0, p=cf.with_d(PAR, 0, 1, 1.0 / 3.0))),
    ("shooting integrator at rtol 1e-6", replace(C0, shoot_rtol=1e-6)),
    ("round-off companion with the face composition from the cell below", replace(C0, comp=dict(face="upwind"))),
    ("missing air marker of station 1 filled by closure", replace(C0, load=dict(fill_air=True))),
    ("stations without an air marker dropped", replace(C0, load=dict(drop_incomplete=True))),
    ("reading error taken as the reproducibility alone (0.0023)", replace(C0, load=dict(u_const=0.0023))),
    ("other reading of the markers with the air read 0.1 high", replace(C0, other_air_shift=0.1)),
    ("friction removed as 1/D12 = 1e3 s/m2 instead of 0", replace(C0, nofric_inv12=1e3)),
]
PARTS = ("flux", "printed", "sep", "data", "v1", "fv")

claims.define_rows([r_ for r_, _ in DEFECTS])
BREAK, CRASH = [], set()
for row, c_ in DEFECTS:
    Mb = {}
    for part in PARTS:
        try:
            with np.errstate(all="ignore"):
                study(c_, (part,), Mb)
        except (ValueError, RuntimeError, np.linalg.LinAlgError, IndexError, KeyError, ZeroDivisionError) as e_:
            print(f"{row} [{part}]: {type(e_).__name__}: {str(e_)[:90]}")
            CRASH.add(row)
    for name in claims.metrics:
        if claims.metrics[name].get("structural"):
            continue
        x_ = Mb.get(name, None)
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue                      # only finite values (rule 11)
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    if not any(r_ == row for r_, _, _ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<66} {'claims failed':>13}")
for r_, _ in DEFECTS:
    print(f"{r_[:66]:<66} {sum(by_row.get(r_, [])):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
print(f"rows with a part that raised: {', '.join(sorted(CRASH)) or 'none'}")
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")
print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCT[k_]}")
print(f"\nrun time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## What the numbers say
#
# The finding, each number set against its own error.

# %%
say("**The printed points distinguish Maxwell-Stefan from the linear and separate binary Stefan profiles under the "
    "page's rule. The vapour-vapour interaction remains undecided.** The two routes that lack the common total flux fail the page's rule (linear profiles: rms <<rl:.4f>>, "
    "t <<tl:+.2f>>; each vapour with only its own Stefan flux: <<rb:.4f>>, <<tb:+.2f>>), against <<rm:.4f>> for "
    "Maxwell-Stefan. The points form three correlated series; with the series as the unit t is <<sl:.2f>> and "
    "<<sb:.2f>>, with the measuring station as the unit <<stl:.2f>> and <<stb:.2f>>. The verdict uses the point-paired t, the rms gap and the sign in every series. The three routes that keep it lie too close to Maxwell-Stefan at the measuring stations for the rule to reject them (rms <<rn:.4f>>, <<re:.4f>>, "
    "<<rw:.4f>>; t <<tn:+.2f>>, <<te:+.2f>>, <<tw:+.2f>>) although their fluxes differ from it by up to <<fmax:.0f>> % (Wilke's rule at the mean of the two end "
    "compositions; <<fif:.0f>> % when it is taken at the interface composition). "
    "The friction fingerprint is undecided under the page's rule: the ratio slope is <<t:.2f>> scaled standard errors from zero and "
    "<<tm:+.2f>> from the Maxwell-Stefan slope, and the label rests on station 1 (without it t is <<t1:.2f>>) and on the weights "
    "(equal weights give <<to:.2f>>). Maxwell-Stefan is not consistent with the points within their "
    "reading error (<<c1:d>> of <<n:d>> within one, <<c2:d>> within two); acetone has the largest species rms "
    "residual (mean residual <<ma:+.4f>>). A4.9 is the page where the interaction is decisive.",
    rl=B["D_rms_linear"], tl=B["D_paired_t_linear"], rb=B["D_rms_binary"], tb=B["D_paired_t_binary"],
    rm=B["D_rms_ms"], rn=B["D_rms_nofric"], re=B["D_rms_eff"], rw=B["D_rms_wilke"], tn=B["D_paired_t_nofric"],
    te=B["D_paired_t_eff"], tw=B["D_paired_t_wilke"], sl=B["D_series_t_linear"], sb=B["D_series_t_binary"],
    stl=B["D_station_t_linear"], stb=B["D_station_t_binary"],
    fmax=100 * max(abs(B[k_]) for k_ in ("T_nf_N1_relgap", "T_nf_N2_relgap", "T_eff_N1_relgap", "T_eff_N2_relgap",
                                          "wilke_N1_gap", "wilke_N2_gap")),
    fif=100 * max(abs(B["wilke_if_N1_gap"]), abs(B["wilke_if_N2_gap"])),
    t=B["D_ratio_t_friction"], t1=B["D_ratio_t_friction_no_st1"], to=B["D_ratio_t_friction_ols"], tm=B["D_ratio_t_vs_ms"], c1=B["D_count_within_u_ms"], c2=B["D_count_within_2u_ms"], n=B["D_n_data"],
    ma=B["D_mean_resid_ms_acetone"])

# %% [markdown]
# What the page does not claim: that the points are Carty and Schrodt's published measurements (they are the book's
# re-plot, read from a scan); that the experiment confirms the Maxwell-Stefan interaction, that Maxwell-Stefan fits
# better than the friction-free or effective-diffusivity routes (the rule cannot separate them), or that it refutes the interaction
# (undecided); that the printed diffusivities are validated (the profiles are blind to a common scale of the
# diffusivities and of $c_t$); that the effective-diffusivity fluxes agree "excellently" in the page's own voice (the
# book's words, with the gaps printed); a cause for the acetone offset or the closure excess, or the validity of the
# quasi-steady assumption (Example 2.1.1 gives only a qualitative argument about the falling liquid level); anything about Arnold's experiments; that the
# lines of the book's Figure 8.11 are the curves of Eq 8.6.2 (not tested); that pymrm adds a result beyond the
# closed form.

# %% [markdown]
# ## What pymrm adds
#
# Nothing the closed form lacks, on this page. pymrm contributes the finite-volume tube (`construct_grad` with
# Dirichlet ends, `construct_div`, `NumJac`, a checked `newton`, and `observed_orders` for the ladder). It applies
# the Stefan bootstrap at every face. The two vapour fluxes and midplane acetone mole fraction converge towards
# their closed-form values at about second order on the tested grids. Every headline number here comes from the
# closed forms of `closed_form.py` and from the digitised points; the friction-free and equal-diffusivity variants
# of the finite-volume model are one argument. The book draws two of the six routes on these points and finds both
# good: Maxwell-Stefan (Figure 2.5, p. 22) and Example 8.6.1 (Figure 8.11, p. 207). It also says that other
# effective-diffusivity formulas give fluxes that "are not as good" (p. 208), and it sets the Wilke route on this
# tube as Exercise 8.30 (p. 492). What the page adds is the other
# four routes on the points, one verdict rule for all, and the sensitivities that show which feature of the
# profiles the points can see.

# %% [markdown]
# ## Reuse
#
# - `model.StefanTube(d_ms, length, c_t, y0, yd, n_z)` is a steady ternary Stefan tube with one stagnant carrier.
#   For another ternary system, change `d_ms`, the end compositions, the length and `c_t` (= P/(R T); at
#   given `d_ms` the fluxes are proportional to it, but gas diffusivities fall as 1/P). For more species, generalise
#   `model.ms_b_matrix` together with the state, boundary data and flux shapes. For variable $T$, adapt `flux`
#   to use facewise `c_t` and `d_ms`.
# - `closed_form.ms_fluxes` and `closed_form.ms_profile` give the exact ternary solution for constant $c_t$ and
#   $D_{ij}$; `route_set` returns the six routes (and the Wilke route at the interface composition) at one
#   parameter set with zero vapour fractions at the top: its friction-free and separate-binary routes assume that
#   top, and for any other top `route_set` raises a `ValueError` and returns nothing. For another top
#   composition take Maxwell-Stefan from `ms_fluxes` with `ms_profile`. Take the friction-free case from
#   `StefanTube(..., inv_d12=0.0)`, or from `n = ms_fluxes(p, inv12=0.0, form="e6")` with
#   `ms_profile_aug(n, eta, p, inv12=0.0)`. Pass `inv12=0.0` in both calls: `ms_profile_aug` raises an error when
#   the fluxes do not reach the top composition with its friction.
#   `verdicts` applies the separability rule, `ratio_fingerprint` the ratio slope. Read the points with
#   `closed_form.load_points`.
# - The flux solvers start near this page's fluxes. For another tube pass
#   `guess=tuple(2 * closed_form.linear_fluxes(p))` to `ms_fluxes`. With an interface air fraction of 0.05 or
#   less and no vapour at the top, pass `guess=tuple(closed_form.nofric_fluxes(p))` instead. These guesses were
#   tested for this page's gas. When the solver does not converge it raises an error, for example with a carrier in
#   which the vapours diffuse ten times faster than in each other, at an air fraction of 0.05. Then use
#   `StefanTube`, started from the friction-free profile. `route_set` has no such argument. `route_set` and `eff_fluxes` search
#   total fluxes from 1e-6 to 0.1 mol/(m2 s) only and raise an error outside that range. For this page's gas
#   `route_set` therefore raises an error for tubes of 12 mm or shorter. It also raises one for long tubes (2 m in
#   a test), because its Maxwell-Stefan solver starts near this page's fluxes. With an interface air fraction of 0.05 or less, start
#   `StefanTube.solve` from the friction-free profile through `x_init`.
# - On this tube the profiles of the effective-diffusivity route of Example 8.6.1 are not separable from
#   Maxwell-Stefan, and its flux gaps are those of the R3 table. The gaps do not carry over to another tube (the
#   book calls its good results here "somewhat fortuitous", p. 207): there, compare `eff_fluxes` with `ms_fluxes`
#   first.
# - For a constant-property Stefan tube with stagnant air and zero vapour fractions at the top, use
#   $y_3 = y_{30}^{1-\eta}$ as a check on the air profile before interaction is discussed.
# - Related pages: `A4.9` (Duncan-Toor: the interaction decisive), `A4.2` (Maxwell-Stefan against Fick), `A4.1`
#   (Wilke's rule), `A4.3` (dusty gas model).
#
# ## References
#
# Taylor, R. and Krishna, R. (1993). *Multicomponent Mass Transfer.* Wiley, New York, ISBN 0-471-57417-1. Read
# for this page: Example 2.1.1 (pp. 21-23, Figure 2.5), Section 8.3 (pp. 162-167), Section 8.6 and Example 8.6.1
# (pp. 204-208, Figure 8.11), Exercise 8.30 (p. 492), Eqs 6.1.13-6.1.14 (p. 126), reference list (p. 556).
#
# Carty, R. and Schrodt, J. T. (1975). *Concentration profiles in ternary gaseous diffusion.* Industrial &
# Engineering Chemistry Fundamentals **14**, 276-278. Origin of the points; cited, not read.

# %%
# Prose literals of this notebook, README.md, meta.yaml and models.yaml, each
# checked against its claim; then the claims report.
SAYS = {
    "D_n_data": ["20"], "D_rms_ms": ["0.0171"], "D_count_within_u_ms": ["1"],
    "D_rms_linear": ["0.1093"], "D_rms_binary": ["0.0705"], "D_rms_nofric": ["0.0134"],
    "D_rms_eff": ["0.0188"], "D_rms_wilke": ["0.0170"], "D_ratio_t_friction": ["1.72"],
    "D_ratio_t_friction_no_st1": ["4.85"], "D_ratio_t_friction_ols": ["3.08"], "D_gap_ratio_binary": ["10.0"],
    "r1_n_within": ["6"], "r1_n_printed": ["8"], "fv_n1_relerr_nz320": ["3.1e-6"],
    "D_paired_t_linear": ["5.05"], "D_paired_t_binary": ["4.72"],
    "D_series_t_linear": ["1.88"], "D_series_t_binary": ["1.83"], "D_station_t_linear": ["5.07"],
    "D_station_t_binary": ["4.27"], "D_count_farther_linear": ["19"], "D_count_farther_binary": ["17"], "D_count_within_2u_ms": ["5"],
    "T_halfunits_ms_N2": ["1.98"], "T_halfunits_eff_N2": ["1.65"], "D_paired_t_nofric": ["-2.38"],
    "D_curve_gap_nofric": ["0.0103"], "D_gap_threshold_nofric": ["0.0160"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"prose literals: {sum(len(v) for v in SAYS.values())} checked against their claims with claims.says")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

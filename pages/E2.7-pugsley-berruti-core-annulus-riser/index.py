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
# title: "Pugsley–Berruti core–annulus riser model: the printed annulus velocity is met with the core-area flux average"
# description: "For the Fig. 7 riser of Pugsley and Berruti's predictive model, with the core radius taken as printed and not computed, the printed annulus velocity of 0.33 m/s comes out, among the readings tested, only when the core solids flux is averaged over the core area, where the mass balance needs it per unit riser area; with the flux per unit riser area the annulus moves at most 0.075 m/s over the rounding corners under every reading tested. The acceleration length, solved in pymrm as a free-length problem, depends on the unprinted tolerance of the search: at a thousandth of a metre per second it is 87 % (core-area basis) or 72 % (riser-area basis) of the length at exact continuity. The 1989 model of Berruti and Kalogerakis at the same condition puts a much thinner annulus carrying more downflow, and eq 11, fitted to gas residence times, places the core boundary well inside the printed core radii; the paper itself says that it underpredicts the radius of zero net particle velocity."
# categories: [sec:E, struct:S2, struct:S7, struct:S10, tier:T1, data:tier6]
# date: 2026-12-20
# ---
#
# # Pugsley and Berruti core-annulus riser model
#
# **Catalog ID:** `E2.7` · **Structures:** `S2`, `S7`, `S10` · **Tier:** T1
#
# **For the Fig. 7 riser of Pugsley and Berruti (1996), with the core radius taken as printed, the printed mean
# velocity of the particles falling at the wall, "0.33 m/s", comes out, among the readings tried, only when the core solids flux is averaged over the core
# area, as the paper's text describes.** The mass balance needs that flux per unit riser area, which gives at most
# 0.075 m/s. The acceleration length depends on an unprinted search tolerance: a thousandth of a metre per second
# gives 87 % of 1.95 m (core-area flux) or 72 % of 2.64 m (riser-area flux), the lengths at zero tolerance. The page
# compares with printed numbers, not measurements.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "E2.7-pugsley-berruti-core-annulus-riser"  # equals the page directory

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
# Imports. pymrm: construct_convflux_upwind and construct_div (the acceleration zone on one grid), newton (the
# bordered system with the free length), checks.find_roots (every length and crossing), checks.observed_orders
# (the cell ladder). numpy and scipy: the closed forms, quadrature, the DOP853 shooting route.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M
import studies as S
from studies import C0

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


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
# In the fast-fluidization regime of a CFB riser, solids rise in a dilute core and fall in a dense layer at the wall.
# Pugsley and Berruti (1996) built a model meant to be fully predictive: given the gas velocity $U_o$, the solids
# flux $G_s$, the riser and the particles, it returns the average voidage, the radial profiles of particle velocity,
# flux and voidage, the core radius, and the axial structure. In the paper's words, the riser is "axially composed of
# two regions: an acceleration zone at the riser base, where solids re-injected from the standpipe are accelerated
# to a constant upward velocity, and a fully-developed flow region" (p. 58). The core radius follows from an analogy with
# counter-current air-water annular flow (eqs 13-21), which needs a solids-wall friction factor $f_w$. The
# paper prints no correlation for it: it names three by citation (Stemerding, Reddy and Pei, Yang; p. 67), says which suits
# which scale of unit, and does not say which one each figure used. The paper validates the model on figures. For one case, Hartge et al.'s 0.40 m
# riser at $U_o$ = 3.7 m/s and $G_s$ = 30 kg/(m² s) (Fig. 7), it states numbers: the core radius
# ($r_c/R$ = 0.956 on the panel), "the core occupies 91.4% of the riser cross-section", and "The average particle
# velocity in the annulus, as calculated by the hydrodynamic model, is 0.33 m/s, which is lower than the terminal
# velocity (0.56 m/s)." (p. 65).
#
# The earlier core-annulus model of Berruti and Kalogerakis (1989, B89) is simpler: it takes the measured average
# voidage and assumes an annulus at minimum-fluidization voidage falling at the terminal velocity. Senior and
# Brereton (1992, S92) write: "Dense particle sheets or streamers are assumed to fall at the walls, surrounding a
# rapid dilute suspension upflow." (p. 281). Their model needs quantities they do not print, so the page uses only
# one exit identity of theirs.

# %% [markdown]
# ## The published model
#
# **Fully developed zone** (P96 eqs 1b-10, 22-26), at a given core radius $x = r_c/R$, $\phi_s = x^2$:
#
# $$\psi = \frac{U_o}{\varepsilon V_p} = 1 + \frac{5.6}{Fr^2} + 0.47\,Fr_t^{0.41}\ \text{(1b)},\qquad
# \varepsilon = \frac{U_o\rho_s}{G_s\psi + U_o\rho_s}\ \text{(3)},$$
#
# with $Fr = U_o/\sqrt{gD_t}$, $Fr_t = V_t/\sqrt{gD_t}$; eq 1a, of Patience et al. as the paper cites it, has
# $5.6/Fr$. The paper proposes eq 1b for risers wider than 0.25 m at $U_o$ below 5 m/s (p. 59). Radial profiles: the particle velocity is a parabola that vanishes at $r_c$ (eq 5),
# $V_{p,r} = V_{p,r=0}\,(1 - r^2/r_c^2)$; the core gas velocity is $U_{g,c} = U_o/\phi$ (eq 6) and
# $V_{p,r=0} = 1.5\,U_{g,c}/\varepsilon_c - V_t$ (eq 7); the solids flux follows Rhodes et al. (eq 8),
# $G_r/G_s = a[1 - (r/R)^m] + 1 - ma/(m+2)$ with $m$ = 5.0, and $a$ follows from $G_r(r_c) = 0$ (eq 9); the
# local voidage is $\varepsilon_r = 1 - G_r/(\rho_s V_{p,r})$ (eq 10). Core averages are area averages over the
# core, $\varepsilon_c = \frac{1}{\pi r_c^2}\int_0^{r_c} 2\pi r\varepsilon_r\,dr$ (eq 22), and then
#
# $$\varepsilon_a = \frac{\phi_s\varepsilon_c - \varepsilon}{\phi_s - 1}\ (23),\quad
# V_{p,c} = \frac{G_c}{\rho_s(1-\varepsilon_c)\phi_s}\ (24),\quad G_a = G_c - G_s\ (25),\quad
# V_{p,a} = \frac{G_a}{\rho_s(1-\varepsilon_a)(1-\phi_s)}\ (26).$$
#
# **The basis of $G_c$.** The paper says $G_c$ "may be obtained in the same way, by integration of the radial
# solids flux profile of Eq. (8)" (p. 60), "the same way" being eq 22, an average over the core area. Two bases
# are run everywhere on the page:
#
# - *literal*: $G_c$ is the core-area average of eq 8, as the text describes, used in eqs 24-26 as printed.
#   Eq 24 then divides a core-area average by $\phi_s$ a second time, and eq 25 subtracts a flux per unit riser area
#   ($G_s$) from a flux per unit core area.
# - *consistent*: $G_c$ is the core flux per unit riser area, the basis on which eq 24 gives the core velocity and
#   eq 25 is a mass balance over the cross-section.
#
# With $m$ = 5 and eqs 5, 8, 10, the core integral is closed: $1 - \varepsilon_c = G_s a x^5 J/(\rho_s V_{p,r=0})$
# with $J = \int_0^1 2t(1-t^5)/(1-t^2)\,dt = 46/15 - 2\ln 2$, so eq 7 becomes a quadratic in $V_{p,r=0}$.
#
# **Acceleration zone** (eqs 27-35). The core particle velocity $V'$ rises from the base, where the voidage is
# $\varepsilon_b$, under drag and gravity (eq 27), with $C_d = K/Re_p^{0.6}$ (eq 29) and $K$ fixed by zero
# acceleration at the developed slip (eq 30). The annulus voidage varies linearly over the zone (eq 31), the
# annulus falls at its developed velocity (eq 32) and the core flux follows from the balance (eq 33,
# per unit core area); $dz = V'\,dt$ (eq 35). Fig. 1 increments the guessed length "until the average particle
# velocity in the core at the end of the acceleration region, $V'_{p,c}$ has reached the value previously calculated
# for the fully-developed flow region, $V_{p,c}$" (p. 62), within a tolerance tol2 (Fig. 1: $V_{pc} - V'_{pc}$ <
# tol2). On $\xi = z/L$ the zone is
#
# $$\frac{dV}{d\xi} = \frac{L}{V}\,g'\left[\left(\frac{V_{sl}}{V_{sl,dev}}\right)^{1.4} - 1\right],\quad
# V_{sl} = \frac{U_{g,c}}{\varepsilon'_c} - V,\quad \varepsilon'_c = 1 - \frac{G'_c(\xi)}{\rho_s V},\quad
# V(0) = \frac{G'_c(0)}{\rho_s(1-\varepsilon_b)},\quad V(1) = V_{p,c} - \mathrm{tol2},$$
#
# $g' = g(\rho_s - \rho_g)/\rho_s$. With eq 30, $d_p$ and $\mu_g$ cancel from eq 27 (checked numerically, V6).
#
# **B89** (eqs 1-8, p. 1011): core flux $E = U_{sc}(1-\varepsilon_c)\rho_s x^2$ with $U_{sc} = U_{gc} - U_t$,
# $U_{gc} = (U_o/\varepsilon_c)/x^2$, $E = G + W$, annulus downflow $W = (1 - x^2)\rho_s(1-\varepsilon_{mf})U_t$,
# combined in eq 7 (which drops the $1/\varepsilon_c$ of eq 4; both readings are run), and
# $x^2 = (\varepsilon_{avg} - \varepsilon_{mf})/(\varepsilon_c - \varepsilon_{mf})$ (eq 8).
#
# | symbol | code | meaning |
# |---|---|---|
# | $x = r_c/R$, $\phi_s$ | `x`, `phi` | core radius ratio, core area fraction |
# | $\varepsilon$, $\varepsilon_c$, $\varepsilon_a$ | `eps`, `epsc`, `epsa` | average, core and annulus voidage |
# | $V_{p,r=0}$, $U_{g,c}$ | `V0`, `Ugc` | centreline particle velocity, core gas velocity |
# | $G_c$, $G_a$ | `Gc`, `Ga` | core and annulus solids flux (basis as above) |
# | $V_{p,c}$, $V_{p,a}$ | `Vpc`, `Vpa` | core and annulus particle velocity ($V_{p,a}$ downward) |
# | $L$, tol2 | `L`, `tol2` | acceleration length, end tolerance |

# %% [markdown]
# ## Parameters and assumptions
#
# The six cornered inputs are printed in the Fig. 7 caption, panel and p. 65 text. The paper also gives $m$ = 5.0 and
# $\varepsilon_b$ = 0.85 on p. 67. Each cornered input is taken at its printed value plus or minus half a unit of its last digit.
# The case captions that give $d_p$ print it in mm where micrometres are meant (p. 66 gives the model range 50 to 350 µm). Page choices (CHOSEN),
# each labelled where it is used:
#
# - $g$ = 9.81 m/s² and $\rho_g$ = 1.2 kg/m³ (the paper prints neither; $\rho_g$ enters only $g'$, and $d_p$,
#   $\mu_g$ cancel, V6).
# - The core radius is the printed $r_c/R$, never solved: eq 17 needs the unprinted $f_w$.
# - Eq 6 as printed, $U_{g,c} = U_o/\phi_s$; the other readings are scored.
# - tol2 = 1e-3 m/s for the headline length, with 1e-2 and 1e-4 beside it (the paper prints no value).
# - B89: $\varepsilon_{avg}$ from P96 eq 3 (B89 needs a measured one, none printed), $U_t = V_t$, and
#   $\varepsilon_{mf}$ in [0.40, 0.50] (B89 prints no number for it; the annulus of its Fig. 2 (p. 1012) is drawn at a higher voidage,
#   and the R2 bounds are not run there).
# - The pymrm grid clusters cells at the inlet (below); the verdict thresholds and validation bounds were fixed in the plan
#   before the run, the grid after it (see V1, V2).

# %%
PR = load_data("pugsley-berruti-1996-printed-cases.csv", page=PAGE, dtype=str)
SB = load_data("senior-brereton-1992-table1.csv", page=PAGE, dtype=str)
P7, H7 = S.fig7(PR, C0)
print("Fig. 7 condition (centre, half unit): " + ", ".join(f"{k} {P7[k]:g} ({H7[k]:g})" for k in P7))
print(f"CHOSEN: g {M.G} m/s2, rho_g {M.RHO_G} kg/m3, eps_b {M.EPS_B}, m {M.M_EXP}, tol2 1e-3 m/s (headline), "
      f"eps_mf window [0.40, 0.50] for B89, grid clustering beta {S.BETA}")

# %% [markdown]
# ## The data
#
# No measured data enter the page. The printed conditions and stated outputs (captions of Figs 2 and 4-10 and the
# text of pp. 64-65; Figs 3 and 11 are not used) are read as strings, so that half a unit of each printed digit can be taken; B89's Table 1 is
# shown to say why that model is run at the P96 condition and not at its own cases (it needs $\varepsilon_{mf}$,
# $U_t$ and a measured voidage profile, which its Table 1 does not give); S92's Table 1 supplies $R_f$. A few points of the drawn Fig. 7
# model curve were digitised to score the readings of eq 6; no result rests on them. The data behind the
# figures belong to the sources the captions cite (column `data_source_as_cited`: Pugsley, Bader et al., Hartge et al.,
# Rhodes et al., Bodelein et al., Yang et al.), which were not consulted.

# %%
for f_ in ("pugsley-berruti-1996-printed-cases.csv", "berruti-kalogerakis-1989-table1.csv",
           "senior-brereton-1992-table1.csv", "pugsley-berruti-1996-fig7-reads.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))
display(PR[["case", "figure", "D_t_m", "d_p_um", "rho_s_kg_m3", "G_s_kg_m2s", "U_o_m_s", "rc_over_R_printed"]])
display(load_data("berruti-kalogerakis-1989-table1.csv", page=PAGE, dtype=str))

# %% [markdown]
# ## PyMRM implementation
#
# The developed zone, the corners, eq 11 and B89 are closed forms (`model.developed`, `model.x11`, `model.b89`);
# `model.developed_quadrature` recomputes the core averages from the radial profiles by quadrature and a fixed
# point, without the closed form (V4).
#
# pymrm solves the acceleration zone. $V$ is convected with unit velocity on $\xi \in [0, 1]$ by
# `construct_convflux_upwind` with a Dirichlet inlet value ($V = V(0)$, the solids entering at the base voidage) and
# an outflow outlet, and `construct_div` with `nu = 0` (height); both are assembled once per grid. The unknowns are
# the $n$ cell values and the length $L$; the residual is the divergence minus the source in each cell plus one
# border row, outlet face flux $= V_{p,c} - \mathrm{tol2}$ (the upwind outlet face flux, read from the operator's
# last row). `newton` solves the $(n+1)$ system with the exact Jacobian (bidiagonal block, a source column in $L$,
# one border row). $V$ and $L$ are both of order one in SI units, so neither is rescaled. The first grid starts from the
# same scheme marched cell by cell at $L$ = 1 m (CHOSEN); each finer grid starts from the coarser solution, each
# cell value repeated on its two halves. When Newton does not converge from that start, the solve restarts from the
# marched profile and, failing that, from the length at which the marched outlet meets the end condition; the number
# of restarts is printed (none in the baseline). The grid (CHOSEN) clusters cells at the inlet, faces at
# $\xi = (e^{4s} - 1)/(e^4 - 1)$ for uniform $s$, nested under halving, because the velocity rises fastest at the inlet (right panel of the R4 figure). On the uniform grid of the plan the measured orders and the Richardson gap are
# printed with V1 and V2.
#
# A second route (route A) integrates the same ODE by scipy DOP853 (rtol 1e-12, atol 1e-14) and finds $L$ with
# `checks.find_roots` on a bracket; it shares the source function, the inlet value $V(0)$ and the end condition $V_{p,c} - \mathrm{tol2}$
# (`model.AccelZone`) with the pymrm route; the check table (scipy, not the page's code) pins its lengths.

# %%
_t = time.time()
STUDIES = {"r1": lambda c: S.r1(PR, c), "v4": lambda c: S.v4(PR, c), "r2": lambda c: S.r2(PR, c),
           "r3": lambda c: S.r3(PR, c), "r6": lambda c: S.r6(SB, c),
           "acc": lambda c: S.acc(PR, c, extra=True), "uni": lambda c: S.uniform_grid(PR, c)}
RES = {}
for sn, f in STUDIES.items():
    _t1 = time.time()
    RES[sn] = f(C0)
    TIMES[sn] = time.time() - _t1
_t1 = time.time()
CV = S.check_rows(PR, RES)
with contextlib.redirect_stdout(io.StringIO()):     # its summary line prints a round-off digit
    _dev = assert_check_values(CV, page=PAGE)
TIMES["check values"] = time.time() - _t1
print(f"{len(_dev)} check values met, each within its own rtol "
      f"(here worst relative deviation {max(abs(v) for v in _dev.values()):.1e})")
BASE = {}
for d_ in RES.values():
    BASE.update({k_: v for k_, v in d_.items() if not k_.startswith("_")})
A = RES["acc"]
_nr0 = RES["acc"]["_restarts"] + RES["uni"]["_restarts"]
print(f"Newton restarts from a marched start in the baseline: {_nr0} (here {_nr0})")
assert _nr0 == 0, f"{_nr0} Newton restarts in the baseline"
assert RES["acc"].get("_v6_raised", 0) == 0, "a V6 variation found no length in the baseline"

# %% [markdown]
# ## Results
#
# ### R1: the annulus particle velocity under the two bases of $G_c$ (C1, the headline)

# %%
B_ = BASE
W7 = S.win_vpa(PR)                     # the printed 0.33 m/s with its half unit
say("**Among the readings tested, the printed annulus velocity, 0.33 m/s, is reproduced only with $G_c$ the core-area average that the text "
    "describes.** At the Fig. 7 condition the literal basis gives $V_{p,a}$ = <<vl:.4f>> m/s and, over the "
    "<<nc:d>> rounding corners, [<<lo:.4f>>, <<hi:.4f>>] m/s, which contains the printed rounding interval "
    "[<<w0:.3f>>, <<w1:.3f>>] with margins <<ml:.4f>> and <<mh:.4f>> m/s. The consistent basis gives <<vc:.4f>> m/s, and at "
    "most <<cm:.4f>> m/s over the corners under all eight combinations of eq 1a or 1b with the four readings of "
    "eq 6, <<c1m:.4f>> m/s short of <<w0:.3f>>. The literal annulus downflow $G_a$ = <<gal:.3f>> kg/(m² s) is "
    "<<rat:.2f>> times the downflow implied by eq 8 (<<gac:.4f>> kg/(m² s)), obtained by subtracting $G_s$ "
    "from the core integral per unit riser area.",
    w0=W7[0], w1=W7[1], vl=B_["tc_Vpa_literal"], nc=B_["n_corners"], lo=B_["c1b_min"], hi=B_["c1b_max"], ml=B_["c1b_margin_lo"],
    mh=B_["c1b_margin_hi"], vc=B_["tc_Vpa_consistent"], cm=B_["c1a_max"], c1m=B_["c1a_margin"],
    gal=B_["tc_Ga_literal"], rat=B_["tc_downflow_ratio"], gac=B_["tc_Ga_consistent"])
_rows = [("eq 1b, U_gc = U_o/phi (as printed)", "div"), ("eq 1b, U_gc = U_o/x", "x"), ("eq 1b, U_gc = U_o", "none"),
         ("eq 1b, U_gc = U_o phi", "mul")]
_tab = pd.DataFrame(
    [(lab, f"[{B_[f'rd_lit_1b_{u}_min']:.4f}, {B_[f'rd_lit_1b_{u}_max']:.4f}]",
      "contains" if B_[f"rd_lit_1b_{u}_min"] <= W7[0] and B_[f"rd_lit_1b_{u}_max"] >= W7[1] else "misses",
      f"{B_[f'rd_cons_1b_{u}_max']:.4f}", f"[{B_[f'rd_V0_{u}_min']:.3f}, {B_[f'rd_V0_{u}_max']:.3f}]")
     for lab, u in _rows]
    + [("eq 1a, U_gc = U_o/phi", f"[{B_['rd_lit_1a_div_min']:.4f}, {B_['rd_lit_1a_div_max']:.4f}]",
        "contains" if B_["rd_lit_1a_div_min"] <= W7[0] and B_["rd_lit_1a_div_max"] >= W7[1] else "misses", "", "")],
    columns=["reading", "literal V_pa over corners (m/s)", f"against [{W7[0]:.3f}, {W7[1]:.3f}]", "consistent V_pa max (m/s)",
             "centreline V_p,r=0 over corners (m/s)"])
display(_tab)
F7 = load_data("pugsley-berruti-1996-fig7-reads.csv", page=PAGE)
_ferr = re.search(r"([\d.]+) m/s", load_meta("pugsley-berruti-1996-fig7-reads.csv", page=PAGE)["acquisition"]["estimated_error"]).group(1)
_v0d = float(F7.loc[F7["quantity"].str.contains("maximum"), "value"].iloc[0])
say("The drawn Fig. 7 model curve (digitised, centreline about <<v0d:.2f>> m/s, read error about <<ferr>> m/s; no "
    "claim rests on it) does not agree with the text under any reading in the table: eq 6 as printed puts the "
    "centreline at <<v0:.3f>> m/s; in Fig. 7 only $U_{g,c} = U_o\\phi_s$ comes near the drawing, and under it the literal "
    "annulus velocity is at least <<mm:.3f>> m/s. Fig. 8 (p. 65), whose curves the page does not digitise, speaks for eq 6 as printed: its drawn "
    "centreline velocities rise with the solids flux, while the text says the core radius decreases with the flux. That is what "
    "$U_o/\\phi_s$ gives, whereas $U_o\\phi_s$ would fall with $\\phi_s$. The page uses eq 6 as printed (CHOSEN) and uses the "
    "drawing only to compare the centreline velocities. At $V_t$ = 0.3 and 0.9 m/s (not a corner) the literal value is <<a:.4f>> and <<b:.4f>> m/s.",
    v0d=_v0d, ferr=_ferr, v0=B_["rd_V0_div"], mm=B_["rd_lit_1b_mul_min"], a=B_["vt0.3_literal"], b=B_["vt0.9_literal"])

# %%
fig, ax = plt.subplots(figsize=(7.2, 3.4))
_labs = ["1b div", "1b x", "1b none", "1b mul", "1a div", "1a x", "1a none", "1a mul"]
for i, (eq, u) in enumerate([("1b", u) for u in ("div", "x", "none", "mul")] + [("1a", u) for u in ("div", "x", "none", "mul")]):
    for b, col in (("literal", "C0"), ("consistent", "C3")):
        lo, hi = RES["r1"]["_rng"][(eq, b, u)]
        ax.plot([i + (0.1 if b == "consistent" else -0.1)] * 2, [lo, hi], color=col, lw=5,
                label=b if i == 0 else None)
ax.axhspan(*W7, color="k", alpha=0.2, label="printed value (half unit)")
ax.set_xticks(range(8), _labs)
ax.set_ylabel("$V_{p,a}$ over the corners (m/s)")
ax.set_xlabel("slip correlation and reading of eq 6 (div = as printed)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R2: the 1989 model at the same condition (C2)
#
# B89 is run at the Fig. 7 condition with $\varepsilon_{avg}$ from P96 eq 3 (CHOSEN), over the 64 corners, eleven
# values of $\varepsilon_{mf}$ in the CHOSEN window, both readings of B89 eq 7, an annulus at the full
# minimum-fluidization holdup (eq 6) or at half of it (the intermittent annulus B89 uses for Brereton's case, p.
# 1012), and both P96 bases.

# %%
say("**B89 puts a much thinner annulus carrying more downflow.** Its core voidage <<ea:.6f>> (eq 7 as printed) or "
    "<<eb:.6f>> (with the $1/\\varepsilon_c$ of eq 4) does not depend on $\\varepsilon_{mf}$; "
    "at the central printed P96 inputs, with eq 7 as printed and full annulus holdup, varying $\\varepsilon_{mf}$ over the chosen window gives $r_c/R$ = <<xl:.4f>> to "
    "<<xh:.4f>> and downflow $W$ = <<wl:.3f>> to <<wh:.3f>> kg/(m² s). Over all cases $r_c/R$ = <<xa:.4f>> to <<xb:.4f>>. "
    "Over the <<n:d>> cases the P96 annulus area is at least <<ar:.3f>> times B89's (threshold 3, margin "
    "<<arm:.3f>>), and B89's downflow is at least <<wgl:.3f>> times P96's literal $G_a$ (threshold 1.5, margin "
    "<<wglm:.3f>>) and <<wgc:.2f>> times the consistent one (threshold 10, margin <<wgcm:.2f>>). The core voidages "
    "of the two models differ by at most <<de:.2e>>.",
    ea=B_["b89_A_epsc"], eb=B_["b89_B_epsc"], xl=B_["b89_A_x_lo"], xh=B_["b89_A_x_hi"], wl=B_["b89_A_W_lo"],
    wh=B_["b89_A_W_hi"], xa=B_["c2_x_min"], xb=B_["c2_x_max"], n=B_["c2_n_cases"], ar=B_["c2_area_min"], arm=B_["c2_area_margin"],
    wgl=B_["c2_WGa_min_literal"], wglm=B_["c2_WGa_margin_literal"], wgc=B_["c2_WGa_min_consistent"],
    wgcm=B_["c2_WGa_margin_consistent"], de=B_["c2_depsc_max_literal"])

# %% [markdown]
# ### R3: eq 11 against the printed core radii (C3)
#
# P96 quotes the gas-tracer correlation of Patience and Chaouki (eq 11) and adds: "However, this correlation
# underpredicts the core radius when defined as the radial location of zero net particle velocity." (p. 60).
# The size of that statement, at the four cases whose core radius the paper prints:

# %%
_t3 = pd.DataFrame([(c, f"{B_[f'x11_{c}']:.4f}", f"{B_[f'x11_{c}_cmax']:.4f}", f"{B_[f'xprinted_{c}']:.3f}",
                     f"{B_[f'gap_{c}']:.4f}") for c in S.CASES3],
                   columns=["case", "eq 11 r_c/R", "max over 16 corners", "printed r_c/R", "gap"])
display(_t3)
say("The gap is the printed $r_c/R$ minus its half unit minus the largest eq 11 value over the corners of $U_o$, "
    "$G_s$, $\\rho_s$, $D_t$. The smallest gap is <<g:.4f>> (threshold 0.10, margin <<m:.4f>>).",
    g=B_["c3_gap_min"], m=B_["c3_margin"])

# %% [markdown]
# ### R4: the acceleration length as a free-length problem (C4)
#
# The zone is solved for each tolerance on the pymrm ladder (n = 250 to 8000, doubling) and by route A.

# %%
_t4 = pd.DataFrame([(b, f"{tol:g}", f"{A[f'Lfin_{b}_{tol:g}']:.5f}", f"{A[f'LR_{b}_{tol:g}']:.6f}",
                     f"{A[f'LA_{b}_{tol:g}']:.6f}") for b in ("literal", "consistent") for tol in S.TOLS],
                   columns=["basis", "tol2 (m/s)", "pymrm n = 8000 (m)", "pymrm Richardson (m)", "route A (m)"])
display(_t4)
say("**The length depends on the unprinted tolerance.** Exact continuity (tol2 = 0) gives <<xl:.3f>> m (literal) and <<xc:.3f>> m "
    "(consistent) in the Fig. 7 case; a tolerance of 1e-2, 1e-3 or 1e-4 m/s stops the search at <<fl2:.0f>>, <<fl3:.0f>> or <<fl4:.0f>> % "
    "of that (literal) and <<fc2:.0f>>, <<fc3:.0f>> or <<fc4:.0f>> % (consistent). From tol2 = 1e-2 to 1e-3 m/s the "
    "Richardson length grows by a factor <<rl:.3f>> (literal) and <<rc:.3f>> (consistent) (threshold 1.25, margin "
    "<<m:.3f>>). The exact crossing $V(1) = V_{p,c}$ is found by route A. With $G'_c$ held at its developed value, the equation is autonomous in $V$ and $V_{p,c}$ is a fixed point that a "
    "solution starting below it cannot cross. Eq 31 makes $G'_c$ vary along the zone. For the Fig. 7 case, as $L$ grows over the range searched, $V(1)$ passes $V_{p,c}$, "
    "reaches estimated peak overshoots of <<ol:.2e>> m/s (at $L$ = <<lol:.3f>> m) and <<oc:.2e>> m/s (at <<loc:.3f>> m), and "
    "returns towards $V_{p,c}$. Near the crossing $V(1)$ changes by <<sl:.2e>> and <<sc:.2e>> m/s per metre of $L$. The "
    "search \"determines the length of the acceleration region without relying on empirical correlations\" (p. 62); "
    "which length it returns depends on tol2, which the paper does not print, and on the length increment, which it "
    "does not print either. The paper prints two acceleration lengths, \"roughly one metre\" and \"roughly 3.5 m\", at 45 and "
    "198 kg/(m² s) in a 0.083 m riser (Fig. 3, p. 63). The page does not test them: neither $r_c/R$ nor $V_t$ is printed for "
    "that case. The solvers here impose the tol2 threshold directly as an equality.",
    rl=A["c4_ratio_literal"], rc=A["c4_ratio_consistent"], m=A["c4_margin"], xl=A["root_literal"],
    xc=A["root_consistent"], ol=A["over_literal"], lol=A["Lover_literal"], oc=A["over_consistent"],
    loc=A["Lover_consistent"], sl=A["slope_literal"], sc=A["slope_consistent"],
    fl2=A["frac_literal_0.01"], fl3=A["frac_literal_0.001"], fl4=A["frac_literal_0.0001"],
    fc2=A["frac_consistent_0.01"], fc3=A["frac_consistent_0.001"], fc4=A["frac_consistent_0.0001"])

# %%
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for b, col in (("literal", "C0"), ("consistent", "C3")):
    fin = A[f"_fin_{b}"]
    Z_ = A[f"_ZA_{b}"]
    s_ = Z_.solve_ivp(A[f"LA_{b}_0.001"])
    xi_ = np.linspace(0, 1, 801)
    for ax, sc_ in zip(axs, ("linear", "log")):
        ax.plot(xi_ * A[f"LA_{b}_0.001"], s_.sol(xi_)[0], color=col, label=f"{b}, route A")
        ax.plot(fin["xc"] * fin["L"], fin["V"], ":", color="k", lw=1, label="pymrm n = 8000" if b == "literal" else None)
        ax.axhline(Z_.Vpc, color=col, lw=0.6, ls="--")
        ax.set_xscale(sc_ if sc_ == "linear" else "symlog", **({} if sc_ == "linear" else {"linthresh": 1e-3}))
        ax.set_xlabel("height z (m)")
axs[0].set_ylabel("core particle velocity V' (m/s)")
axs[0].legend(fontsize=8)
axs[1].set_title("same, height on a symlog axis", fontsize=9)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R5: what the reading does to the length (C5), and the base voidage

# %%
say("At tol2 = 1e-3 m/s the consistent basis gives a length <<d:.4f>> m longer than the literal one (Richardson "
    "values; threshold 0.10 m, margin <<m:.4f>> m); the inlet velocities differ too, $V(0)$ = <<v0l:.4f>> and "
    "<<v0c:.4f>> m/s. The base voidage, held at 0.85 in the paper, moves the length (route A, tol2 = 1e-3) to "
    "<<e8l:.4f>> / <<e9l:.4f>> m (literal) and <<e8c:.4f>> / <<e9c:.4f>> m (consistent) at $\\varepsilon_b$ = 0.80 / "
    "0.90. The paper says the predicted axial pressure-drop profile under fast fluidization conditions is \"relatively insensitive\" to $\\varepsilon_b$ "
    "(p. 67). The page checks how $\\varepsilon_b$ affects the predicted length.",
    d=A["c5_diff"], m=A["c5_margin"], v0l=A["V00_literal"], v0c=A["V00_consistent"], e8l=A["epsb0.80_literal"],
    e9l=A["epsb0.90_literal"], e8c=A["epsb0.80_consistent"], e9c=A["epsb0.90_consistent"])

# %% [markdown]
# ### R6: Senior and Brereton's exit identity

# %%
say("S92 eqs 5 and 6 at the exit give the dilute upflow $1/(1 - R_f)$ and the streamer downflow $R_f/(1 - R_f)$ "
    "times $G_sA_t$, an identity of the two equations at the printed $R_f$ (Table 1, p. 291): <<du:.2f>> and "
    "<<su:.2f>> for the UBC unit ($R_f$ <<rfu:.2f>>), <<ds:.2f>> and <<ss:.3f>> for Studsvik ($R_f$ <<rfs:.2f>>). The rest of "
    "the S92 model cannot be run from the paper: the terminal velocity, the gas properties at 845 °C, the "
    "smooth-pipe friction factor and the constants of eq 29 are not printed. S92 plot these flow rates against height in "
    "their Fig. 8 (p. 292).",
    rfu=float(SB.set_index("quantity").loc["R_f", "UBC"]), rfs=float(SB.set_index("quantity").loc["R_f", "Studsvik"]),
    du=B_["s92_dilute_UBC"], su=B_["s92_streamer_UBC"], ds=B_["s92_dilute_Studsvik"], ss=B_["s92_streamer_Studsvik"])

# %% [markdown]
# ## Validation
#
# - **V1, orders.** `checks.observed_orders` of $L$(tol2 = 1e-3) over the ladder, four orders per basis, window
#   [0.95, 1.05] fixed before the run (first-order upwind).
# - **V2, two routes.** Richardson ($p$ = 1, n = 4000 and 8000) against route A, bound 2e-5 m fixed before the run.
# - **V3, round-off companion.** The conservative scheme telescopes: $\sum_i \Delta\xi_i S_i = V_{out} - V(0)$ up to
#   the Newton residual; bound 1e-12 of max $|V|$ on the finest grid.
# - **V4, closed forms against quadrature.** $G_c$ per riser area, $\varepsilon_c$ and $V_{p,r=0}$ by quadrature
#   of the profiles and a fixed point, and $J$ by quadrature, relative bound 1e-10. Identity: eq 8 over the whole
#   section returns $G_s$ for any $a$.
# - **V5, transcription.** $100x^2$ over the rounding interval of 0.956 against the printed 91.4 %.
# - **V6, cancellation.** $L$ at $d_p$ = 300 µm alone and at $\mu_g$ = 4.1e-5 Pa s alone against 120 µm, 1.8e-5 Pa s
#   (the larger gap; a variation that leaves no crossing is skipped and counted), and
#   $2\,L(2g)$ against $L(g)$ at fixed developed state: identities of eqs 27, 29, 30, relative bound 1e-9.

# %%
_pc7, _ph7 = S.cell(PR, "fig7", "core_percent_printed")
_uni_o = [B_[f"uni_o{e}_{b}"] for b in ("literal", "consistent") for e in ("min", "max")]
V1_OK = min(_uni_o) >= 0.95 and max(_uni_o) <= 1.05
V2_OK = max(B_["uni_gap_literal"], B_["uni_gap_consistent"]) <= 2e-5
_uni_w = lambda ok: "holds" if ok else "is missed"    # noqa: E731
say("V1: orders <<o1:.4f>> to <<o2:.4f>> (literal) and <<o3:.4f>> to <<o4:.4f>> (consistent). V2: "
    "|Richardson - route A| = <<g1:.1e>> and <<g2:.1e>> m (bound 2e-5). On the uniform grid of the plan the same "
    "ladder gives orders <<u1:.3f>> to <<u2:.3f>> and <<u3:.3f>> to <<u4:.3f>>, and Richardson gaps <<ug1:.2e>> and "
    "<<ug2:.2e>> m: V1 <<w1>> there, V2 <<w2>> (bound 2e-5 m, exceeded by <<um1:.2e>> and <<um2:.2e>> m). V3: below 1e-12 of max |V| (here <<t1:.1e>>, <<t2:.1e>>). V4: "
    "largest relative gap below 1e-10 (here <<v4:.1e>>); eq 8 over the section returns $G_s$ to <<e8:.1e>>. V5: "
    "100 x² over [<<x0:.4f>>, <<x1:.4f>>] contains [<<p0:.2f>>, <<p1:.2f>>] with margins <<m5a:.4f>> and <<m5b:.4f>>. V6: relative "
    "change <<v6a:.1e>> (literal) and <<v6b:.1e>> (consistent), the larger of $d_p$ alone and $\\mu_g$ alone, and <<g10a:.1e>>, <<g10b:.1e>> ($L g'$), each below 1e-9.",
    o1=A["v1_min_literal"], o2=A["v1_max_literal"], o3=A["v1_min_consistent"], o4=A["v1_max_consistent"],
    g1=A["v2_gap_literal"], g2=A["v2_gap_consistent"], u1=B_["uni_omin_literal"], u2=B_["uni_omax_literal"],
    u3=B_["uni_omin_consistent"], u4=B_["uni_omax_consistent"], ug1=B_["uni_gap_literal"],
    ug2=B_["uni_gap_consistent"], w1=_uni_w(V1_OK), w2=_uni_w(V2_OK), um1=B_["uni_gap_literal"] - 2e-5,
    um2=B_["uni_gap_consistent"] - 2e-5, t1=A["v3_literal"], t2=A["v3_consistent"], v4=B_["v4_max_rel"],
    x0=P7["x"] - H7["x"], x1=P7["x"] + H7["x"], p0=_pc7 - _ph7, p1=_pc7 + _ph7, e8=B_["eq8_full_rel"], m5a=B_["v5_margin_lo"], m5b=B_["v5_margin_hi"], v6a=A["v6_literal"],
    v6b=A["v6_consistent"], g10a=A["lg_literal"], g10b=A["lg_consistent"])

# %% [markdown]
# ### Claims
#
# The registered claims are listed below. Values are held to the baseline; verdicts are margins to thresholds
# fixed in the plan before the run (CHOSEN); identities are labelled so.


# %%
def register(B, A):
    """All claims, from one dict of results."""
    VALS9 = (["tc_Vpa_literal", "tc_Vpa_consistent", "tc_Vpa_1a_literal", "tc_Vpa_1a_consistent", "tc_Vpc_literal",
              "tc_Vpc_consistent", "tc_Ga_literal", "tc_Ga_consistent", "tc_Gc_literal", "tc_eps", "tc_Ugc",
              "tc_V0", "tc_epsc", "tc_epsa", "tc_downflow_ratio", "core_pct", "c1b_min", "c1b_max", "c1a_max"]
             + [f"rd_lit_1b_{u}_{e}" for u in ("div", "mul", "none", "x") for e in ("min", "max")]
             + [f"rd_cons_1b_{u}_max" for u in ("div", "mul", "none", "x")]
             + ["rd_lit_1a_div_min", "rd_lit_1a_div_max", "rd_V0_div"]
             + [f"rd_V0_{u}_{e}" for u in ("div", "mul", "none", "x") for e in ("min", "max")]
             + [f"vt{v}_{b}" for v in (0.3, 0.9) for b in ("literal", "consistent")]
             + ["b89_A_epsc", "b89_B_epsc", "b89_A_x_lo", "b89_A_x_hi", "b89_A_W_lo", "b89_A_W_hi",
                "c2_WGa_min_literal", "c2_WGa_min_consistent", "c2_area_min", "c2_depsc_max_literal", "c2_x_min", "c2_x_max"]
             + [f"x11_{c}{s}" for c in S.CASES3 for s in ("", "_cmax")] + [f"gap_{c}" for c in S.CASES3]
             + ["c3_gap_min", "s92_dilute_UBC", "s92_streamer_UBC", "s92_dilute_Studsvik", "s92_streamer_Studsvik",
                "V00_literal", "V00_consistent"])
    for n_ in VALS9:
        claims.value(n_, B[n_], rtol=1e-9)
    for b in ("literal", "consistent"):
        for tol in S.TOLS:
            claims.value(f"LR_{b}_{tol:g}", A[f"LR_{b}_{tol:g}"], rtol=1e-6, note="pymrm Richardson length [m]")
            claims.value(f"LA_{b}_{tol:g}", A[f"LA_{b}_{tol:g}"], rtol=1e-7, note="route A length [m]")
            claims.value(f"Lfin_{b}_{tol:g}", A[f"Lfin_{b}_{tol:g}"], rtol=1e-6, note="pymrm n = 8000 [m]")
        for n_ in (f"c4_ratio_{b}", f"root_{b}", f"epsb0.80_{b}", f"epsb0.90_{b}"):
            claims.value(n_, A[n_], rtol=1e-6)
        for tol in S.TOLS:
            claims.value(f"frac_{b}_{tol:g}", A[f"frac_{b}_{tol:g}"], rtol=1e-6,
                         note="route A length at the tolerance over route A length at exact continuity [%]")
        claims.value(f"over_{b}", A[f"over_{b}"], rtol=1e-4, note="bounded maximum of V(1) - V_pc [m/s]")
        claims.value(f"Lover_{b}", A[f"Lover_{b}"], rtol=1e-3, note="location of a maximum [m]")
        claims.value(f"slope_{b}", A[f"slope_{b}"], rtol=1e-3, note="central difference, h = 1e-4 m")
        claims.value(f"uni_gap_{b}", B[f"uni_gap_{b}"], rtol=1e-3, note="uniform grid, Richardson minus route A [m]")
        claims.value(f"uni_omin_{b}", B[f"uni_omin_{b}"], rtol=1e-6)
        claims.value(f"uni_omax_{b}", B[f"uni_omax_{b}"], rtol=1e-6)
        claims.bound(f"v2_gap_{b}", A[f"v2_gap_{b}"], max=2e-5, basis="tolerance",
                     note="pymrm Richardson (p = 1, 4000/8000) against route A [m], window fixed before the run")
        claims.bound(f"v3_{b}", A[f"v3_{b}"], max=1e-12, basis="identity",
                     note="telescoping sum of the conservative scheme over max |V|, finest grid")
        claims.bound(f"v6_{b}", A[f"v6_{b}"], max=1e-9, basis="identity",
                     note="L(1e-3) at d_p 300 um alone and mu_g 4.1e-5 alone (larger gap) against 120 um, 1.8e-5 (eqs 27, 29, 30)")
        claims.bound(f"lg_{b}", A[f"lg_{b}"], max=1e-9, basis="identity",
                     note="2 L(2 g) against L(g): L g' invariant under eqs 27, 29, 30")
    claims.value("c5_diff", A["c5_diff"], rtol=1e-5, note="Richardson lengths, consistent minus literal [m]")
    claims.exact("n_corners", B["n_corners"], structural=True, note="2^6 rounding corners of six printed inputs")
    claims.exact("c2_n_cases", B["c2_n_cases"], structural=True, note="64 corners x 11 eps_mf x 2 x 2 x 2")
    CH = "threshold fixed in the plan before the run (CHOSEN)"
    BOUNDS = [  # name, min, max, basis, note, structural
        ("c1a_margin", 0.0, None, "chosen", "0.325 minus the largest consistent V_pa over corners and readings; " + CH, False),
        ("c1b_margin_lo", 0.0, None, "chosen", "0.325 minus the smallest literal V_pa over the corners; " + CH, False),
        ("c1b_margin_hi", 0.0, None, "chosen", "largest literal V_pa over the corners minus 0.335; " + CH, False),
        ("c1_interior_excess", None, 1e-14, "identity", "extremes over a 3^6 interior grid lie at the corners", True),
        ("c2_area_margin", 0.0, None, "chosen", "smallest P96/B89 annulus area ratio minus 3; " + CH, False),
        ("c2_WGa_margin_literal", 0.0, None, "chosen", "smallest W/G_a (literal) minus 1.5; " + CH, False),
        ("c2_WGa_margin_consistent", 0.0, None, "chosen", "smallest W/G_a (consistent) minus 10; " + CH, False),
        ("c3_margin", 0.0, None, "chosen", "smallest gap minus 0.10; " + CH, False),
        ("c4_margin", 0.0, None, "chosen", "smaller of the two L(1e-3)/L(1e-2) ratios minus 1.25; " + CH, False),
        ("c5_margin", 0.0, None, "chosen", "L(1e-3) consistent minus literal, minus 0.10 m; " + CH, False),
        ("v1_min", 0.95, None, "theory", "first-order upwind, four orders per basis, two bases", False),
        ("v1_max", None, 1.05, "theory", "first-order upwind, four orders per basis, two bases", False),
        ("v4_max_rel", None, 1e-10, "tolerance", "closed forms against quadrature and a fixed point", False),
        ("eq8_full_rel", None, 1e-10, "identity", "eq 8 over the whole section returns G_s for any a", True),
        ("v5_margin_lo", 0.0, None, "chosen", "91.35 minus 100 x^2 at x = 0.9555; " + CH, False),
        ("v5_margin_hi", 0.0, None, "chosen", "100 x^2 at x = 0.9565 minus 91.45; " + CH, False),
    ]
    for n_, lo_, hi_, b_, note_, s_ in BOUNDS:
        claims.bound(n_, (B | A)[n_], min=lo_, max=hi_, basis=b_, note=note_, structural=s_)


register(BASE, A)
print(f"{len(claims.metrics)} claims registered")


# %% [markdown]
# ### The break table
#
# The first row reruns the clean configuration. Each other row changes one configuration field and
# reruns the studies selected for that field. The control and the two drag-calibration or drag-law defect rows also rerun
# the acceleration overshoot, slope and identity checks. A row that applies a defect to one route only
# says so in its label.

# %%
def metrics(res):
    """The flat dict of claim inputs from a set of study results."""
    out = {}
    for d_ in res.values():
        out.update({k_: v for k_, v in d_.items() if not k_.startswith("_")})
    return out


READS = {"r1": {"eq", "ugc", "Vt_shift", "swap_basis", "area_power", "area_x"}, "v4": {"quad_m", "Vt_shift"},
         "r2": {"eq", "ugc", "Vt_shift", "swap_basis", "b89_from_p96"}, "r3": {"x11_exp"}, "r6": {"s92_swap"},
         "acc": {"eq", "ugc", "Vt_shift", "swap_basis", "cons_fed_literal", "vsd_at_vt", "drag", "fv_rho_g",
                 "fv_src_sqrt", "tele_eps_b", "fv_ladder_offset"},
         "uni": {"eq", "ugc", "Vt_shift", "swap_basis", "vsd_at_vt", "drag", "fv_src_sqrt", "fv_ladder_offset"}}
EXTRA = {"vsd_at_vt", "drag"}          # rows that also rerun the overshoot, slope and identity studies
ROWS = [  # (label, configuration)
    ("control: clean rerun", C0),
    ("G_c bases exchanged everywhere", replace(C0, swap_basis=True)),
    ("eq 1a in place of eq 1b everywhere", replace(C0, eq="1a")),
    ("eq 6 read U_g,c = U_o everywhere", replace(C0, ugc="none")),
    ("V_t = 0.57 m/s (printed 0.56 plus one unit)", replace(C0, Vt_shift=0.01)),
    ("eq 11 exponent 0.83 Fr for 0.083 Fr", replace(C0, x11_exp=0.83)),
    ("B89 annulus at P96's eps_a and V_pa", replace(C0, b89_from_p96=True)),
    ("eq 30: K calibrated at V_t everywhere", replace(C0, vsd_at_vt=True)),
    ("eq 28 drag in place of eqs 29-30 everywhere", replace(C0, drag="eq28")),
    ("consistent zone given the literal V_pa, eps_a, V_pc", replace(C0, cons_fed_literal=True)),
    ("pymrm route only: rho_g = 0 in the buoyancy", replace(C0, fv_rho_g=0.0)),
    ("pymrm route only: source x (1 + 1/sqrt(n))", replace(C0, fv_src_sqrt=1.0)),
    ("pymrm route only: ladder n - 50 cells, ratio 2 assumed", replace(C0, fv_ladder_offset=-50)),
    ("telescoping sum only: V(0) at eps_b = 0.80", replace(C0, tele_eps_b=0.80)),
    ("quadrature route only: m = 4", replace(C0, quad_m=4.0)),
    ("core area read as 100 x", replace(C0, area_power=1.0)),
    ("core-area check only: r_c/R read 0.955", replace(C0, area_x=-0.001)),
    ("S92 Table 1: R_f columns exchanged", replace(C0, s92_swap=True)),
]
_t = time.time()
claims.define_rows([r_ for r_, _ in ROWS])
BREAK, CRASH, T_ROW, NRES = [], set(), {}, {}
for row, cfg in ROWS:
    _tr = time.time()
    ctl = row.startswith("control")
    changed = {f for f in cfg.__dataclass_fields__ if getattr(cfg, f) != getattr(C0, f)}
    res = {}
    for sn in STUDIES:
        if not (ctl or changed & READS[sn]):
            res[sn] = RES[sn]
            continue
        try:
            if sn == "acc":
                res[sn] = S.acc(PR, cfg, extra=ctl or bool(changed & EXTRA))
            else:
                res[sn] = STUDIES[sn](cfg)
        except (ValueError, RuntimeError, ZeroDivisionError) as e:
            print(f"{row} [{sn}]: {type(e).__name__}: {str(e)[:90]}")
            CRASH.add(row)
            res[sn] = {k_: np.nan for k_ in RES[sn] if not k_.startswith("_")}   # recorded as nan, rule 11
    NRES[row] = sum(res[sn].get("_restarts", 0) for sn in ("acc", "uni"))
    Mb = metrics(res)
    for name in claims.metrics:
        x_ = Mb.get(name, None)
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_) and row not in CRASH):
            continue
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    T_ROW[row] = time.time() - _tr
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
_bad = [(r_, m_) for r_, m_, c_ in BREAK if r_.startswith("control") and c_]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<56} {'claims failed':>13}   Newton restarts")
for r_, _ in ROWS:
    print(f"{r_[:56]:<56} {sum(by_row.get(r_, [])):13d}   {NRES[r_]:3d} (here {T_ROW[r_]:.1f} s)")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}; rows with a study that raised: {', '.join(sorted(CRASH)) or 'none'}")
_verdicts = {"C1a (bases exchanged)": ("G_c bases exchanged everywhere", "c1a_margin"),
             "C1b (eq 1a)": ("eq 1a in place of eq 1b everywhere", "c1b_margin_hi"),
             "C2 (B89 annulus from P96)": ("B89 annulus at P96's eps_a and V_pa", "c2_area_margin"),
             "C3 (exponent 0.83)": ("eq 11 exponent 0.83 Fr for 0.083 Fr", "c3_margin"),
             "C4 (K at V_t)": ("eq 30: K calibrated at V_t everywhere", "c4_margin"),
             "C5 (consistent zone fed literal)": ("consistent zone given the literal V_pa, eps_a, V_pc", "c5_margin")}
print("verdict rows: " + "; ".join(f"{k} {'caught' if any(r_ == v[0] and m_ == v[1] and c_ for r_, m_, c_ in BREAK) else 'NOT caught'}"
                                   for k, v in _verdicts.items()))
print(f"\nrun time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the paper's program used the literal basis (the tested readings reproduce the printed 0.33 m/s
# only on that basis). That the paper is wrong, or any value of $f_w$: the core radius is taken as printed and $f_w$ is not
# back-computed. Any agreement with experiment: no measured data are on the page. Anything from the drawn Fig. 7
# curve. That the 8.4 m pressure drop separates or hides the two readings. The paper's statement that the predicted axial pressure-drop
# profile under fast fluidization conditions is relatively insensitive to $\varepsilon_b$. B89 against its own Table 1 cases, which cannot be
# run from that paper. Any prediction of the S92 model.

# %% [markdown]
# ## What pymrm adds
#
# The acceleration zone, and only that: pymrm solves it as one bordered Newton system in the cell values and the free
# length, with `construct_convflux_upwind` and `construct_div` on a grid clustered at the inlet, the length as one
# extra unknown fixed by the outlet face flux, and `checks.observed_orders` for the ladder; `checks.find_roots`
# locates every length of route A. The clustered-grid Richardson lengths agree with scipy shooting (route A) within the prescribed bound. The main developed-zone, corner, eq 11 and 1989 model results use closed forms and need no pymrm; V4 checks the developed-zone closed form by quadrature and a fixed point. The exact crossing
# (tol2 = 0) is reported from route A only. It is the first riser page in section E: the model is limited to the fast
# fluidization and pneumatic transport regimes (p. 58), while E2.1 to E2.4 treat bubbling and turbulent beds.

# %% [markdown]
# ## Reuse
#
# - Another riser: call `model.developed` with its $U_o$, $G_s$, $\rho_s$, $D_t$, $V_t$ and the ratio $r_c/R$ (not the core
#   radius in metres), pass `basis="consistent"` (the default is the core-area average), and choose the slip factor. The default, eq 1b, is the paper's proposal for risers wider than 0.25 m at $U_o$ below 5 m/s (p. 59);
#   outside that range pass `eq="1a"`. The model takes $r_c/R$ as an input; solving it from eq 17 needs a solids-wall
#   friction factor. It must exceed 0.778, because eq 9 gives no positive $a$ at or below that value and the function
#   raises. Eq 11 (`model.x11`) falls below it for the risers of Figs 5, 7 and 9; for that of Fig. 6 it gives 0.800, and
#   the state then fails the check below.
# - Check the state that `model.developed` returns: `Vpa` must be positive, and `epsa` must lie below `epsc` and above the
#   voidage of a settled bed, about 0.4. Outside its range eq 1b often breaks the second condition; a thin annulus or a
#   high solids flux can break the last one. The check is necessary, not sufficient: a state with a small $r_c/R$ can
#   pass and still have an annulus that falls at several metres per second.
# - The basis of $G_c$ is one argument (`basis`). In a model of your own use the core flux per unit riser area, which
#   closes the mass balance with eq 8; run the core-area average only to find out which basis a printed number came from.
# - The acceleration zone: `model.AccelZone` takes a developed state that passes this check and has `epsc` above the
#   voidage at the base (`eps_b`, 0.85 by default); `fv_solve` is the pattern for an ODE whose length is fixed by an end condition (a bordered row in `newton`). The scheme is first order, so
#   solve on $n$ and $2n$ cells and extrapolate. The stretched grid (`beta=4`; the default is uniform) makes the
#   extrapolated length more accurate in the Fig. 7 case, but not the length at a given $n$.
# - State the end tolerance `tol2` with every length. Then, with the default drag (eq 30), compare `epsa` with `eps_b`. If
#   `epsa` is higher, as in the Fig. 7 case, the end velocity overshoots and the length at zero tolerance exists; how
#   strongly `tol2` changes the length differs from case to case. If `epsa` is lower, there is no length at zero
#   tolerance: it grows without bound, in the limit as 1/tol2.
# - Related pages: E2.4 (Thompson, Bi and Grace: bubbling to turbulent, the same rounding-corner method), E2.1
#   (Kunii and Levenspiel bubbling bed), E2.3 (Grace's regime map), E1.6, A1.8, A1.5.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
